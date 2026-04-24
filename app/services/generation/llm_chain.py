"""
app/services/generation/llm_chain.py
--------------------------------------
LLM generation layer using LangChain Expression Language (LCEL).

Architecture:
  retriever → context formatting → ChatPromptTemplate → ChatOpenAI → StrOutputParser

Anti-hallucination guardrails:
  - temperature=0 for maximum determinism
  - Explicit instruction to declare "Insufficient context" rather than guessing
  - Source metadata is surfaced alongside every answer

Design pattern: LCEL pipeline composition — each step is a Runnable,
making the chain easily testable, composable, and observable.
"""

import logging
from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

from app.core.config import get_settings
from app.core.exceptions import InsufficientContextError, LLMGenerationError
from app.services.retrieval.faiss_store import similarity_search

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt Template
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert Knowledge Assistant for an enterprise documentation system.
Your task is to answer the user's question using ONLY the provided context.

Rules:
1. Base your answer exclusively on the context below.
2. If the context does not contain sufficient information to answer the question, respond EXACTLY with: "Insufficient context to formulate an answer."
3. Do NOT fabricate facts, statistics, or references.
4. Cite the source document name when referencing specific information.
5. Be concise, accurate, and professional.

Context:
{context}
"""

HUMAN_PROMPT = "Question: {question}"

_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT),
    ]
)


# ---------------------------------------------------------------------------
# Context Formatting
# ---------------------------------------------------------------------------

def _format_context(docs_with_scores: list[tuple[Document, float]]) -> str:
    """
    Convert retrieved (Document, score) pairs into a structured context string.
    Each chunk is prefixed with its source and relevance score for grounding.
    """
    if not docs_with_scores:
        return "No relevant context found."

    sections = []
    for i, (doc, score) in enumerate(docs_with_scores, start=1):
        source = doc.metadata.get("file_name", doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page", "")
        page_info = f" (page {page})" if page != "" else ""
        sections.append(
            f"[Source {i}: {source}{page_info} | Relevance: {score:.2f}]\n"
            f"{doc.page_content.strip()}"
        )

    return "\n\n---\n\n".join(sections)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_answer(
    query: str,
    k: int = 4,
    score_threshold: float = 0.3,
) -> dict[str, Any]:
    """
    Execute the full RAG pipeline for a single query.

    Steps:
      1. FAISS similarity_search → top-k relevant chunks
      2. Format chunks into structured context string
      3. Invoke LLM chain: prompt | ChatOpenAI | StrOutputParser
      4. Return structured response with answer + sources

    Args:
        query:           User's natural language question.
        k:               Number of chunks to retrieve from FAISS.
        score_threshold: Minimum relevance score to include a chunk.

    Returns:
        {
          "answer":  str,
          "sources": list[dict]  # [{"source": str, "chunk_index": int, "score": float}]
        }

    Raises:
        InsufficientContextError: If no chunks pass the score threshold.
        LLMGenerationError:       If the OpenAI API call fails.
    """
    settings = get_settings()

    # Step 1: Retrieve relevant chunks
    docs_with_scores = similarity_search(query, k=k, score_threshold=score_threshold)

    if not docs_with_scores:
        raise InsufficientContextError(
            f"No documents with relevance >= {score_threshold} found for query: '{query}'"
        )

    # Step 2: Build context string
    context = _format_context(docs_with_scores)

    # Step 3: LLM chain
    llm = ChatOpenAI(
        model=settings.llm_model_name,
        temperature=settings.llm_temperature,
        openai_api_key=settings.openai_api_key,
    )

    chain = _prompt | llm | StrOutputParser()

    try:
        logger.info("Invoking LLM for query: '%s'", query[:80])
        answer = chain.invoke({"context": context, "question": query})
    except Exception as exc:
        raise LLMGenerationError(f"LLM generation failed: {exc}") from exc

    # Step 4: Build structured source list
    sources = [
        {
            "source": doc.metadata.get("file_name", doc.metadata.get("source", "unknown")),
            "chunk_index": doc.metadata.get("chunk_index", 0),
            "page": doc.metadata.get("page", None),
            "relevance_score": round(score, 4),
        }
        for doc, score in docs_with_scores
    ]

    logger.info("Answer generated. Sources used: %d", len(sources))

    return {"answer": answer.strip(), "sources": sources}
