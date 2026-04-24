"""
app/services/retrieval/faiss_store.py
---------------------------------------
FAISS vector store management layer.

Responsibilities:
  1. Build a FAISS index from a list of Document chunks.
  2. Persist the index to disk (index.faiss + index.pkl).
  3. Load the persisted index into memory on application startup.
  4. Execute similarity_search / similarity_search_with_score queries.

Design pattern: Singleton — the store is loaded once via a module-level
cached instance and shared across request lifetimes to avoid repeated
disk I/O.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from app.core.config import get_settings
from app.core.exceptions import (
    EmbeddingGenerationError,
    VectorStoreNotFoundError,
    VectorStoreWriteError,
)

logger = logging.getLogger(__name__)

# Module-level singleton — initialized at startup
_faiss_store: Optional[FAISS] = None


def _get_embeddings() -> OpenAIEmbeddings:
    """Factory: return a configured OpenAIEmbeddings instance."""
    settings = get_settings()
    return OpenAIEmbeddings(
        model=settings.embedding_model_name,
        openai_api_key=settings.openai_api_key,
    )


def build_and_persist_store(documents: List[Document]) -> FAISS:
    """
    Build a FAISS index from chunked documents and persist it to disk.

    Args:
        documents: Chunked LangChain Document objects (output of chunker.py).

    Returns:
        The instantiated FAISS store.

    Raises:
        EmbeddingGenerationError: If the OpenAI embeddings API call fails.
        VectorStoreWriteError:    If disk serialization fails.
    """
    global _faiss_store

    if not documents:
        raise ValueError("Cannot build FAISS store from an empty document list.")

    settings = get_settings()
    store_path = settings.get_vector_store_path()
    index_name = settings.faiss_index_name

    logger.info("Generating embeddings for %d chunks...", len(documents))

    try:
        embeddings = _get_embeddings()
        store = FAISS.from_documents(documents, embeddings)
    except Exception as exc:
        raise EmbeddingGenerationError(
            f"Failed to generate embeddings: {exc}"
        ) from exc

    try:
        store.save_local(str(store_path), index_name=index_name)
        logger.info(
            "FAISS index persisted to: %s/%s.*",
            store_path,
            index_name,
        )
    except Exception as exc:
        raise VectorStoreWriteError(
            f"Failed to save FAISS index: {exc}"
        ) from exc

    _faiss_store = store
    return store


def load_store() -> FAISS:
    """
    Load the FAISS index from disk into the module-level singleton.

    Call this during FastAPI's startup lifespan event so the index
    is warm for the first request.

    Returns:
        The loaded FAISS store.

    Raises:
        VectorStoreNotFoundError: If no persisted index exists on disk.
    """
    global _faiss_store

    settings = get_settings()
    store_path = settings.get_vector_store_path()
    index_name = settings.faiss_index_name
    index_file = store_path / f"{index_name}.faiss"

    if not index_file.exists():
        raise VectorStoreNotFoundError(
            f"FAISS index not found at '{index_file}'. "
            "POST /ingest at least one document first."
        )

    try:
        embeddings = _get_embeddings()
        store = FAISS.load_local(
            str(store_path),
            embeddings,
            index_name=index_name,
            allow_dangerous_deserialization=True,  # required for pickle loading
        )
        _faiss_store = store
        logger.info("FAISS index loaded from: %s", store_path)
        return store
    except VectorStoreNotFoundError:
        raise
    except Exception as exc:
        raise VectorStoreNotFoundError(
            f"Failed to load FAISS index: {exc}"
        ) from exc


def get_store() -> FAISS:
    """
    Return the active FAISS store singleton.

    Raises:
        VectorStoreNotFoundError: If the store has not been initialised.
    """
    if _faiss_store is None:
        raise VectorStoreNotFoundError(
            "Vector store is not initialised. "
            "Ensure the application started correctly and POST /ingest has been called."
        )
    return _faiss_store


def similarity_search(
    query: str,
    k: int = 4,
    score_threshold: float = 0.0,
) -> List[Tuple[Document, float]]:
    """
    Execute a cosine similarity search against the FAISS index.

    Args:
        query:           Raw user query string.
        k:               Number of top results to return.
        score_threshold: Minimum relevance score (0–1). Chunks below
                         this threshold are filtered out.

    Returns:
        List of (Document, score) tuples ordered by descending relevance.
    """
    store = get_store()

    results: List[Tuple[Document, float]] = store.similarity_search_with_relevance_scores(
        query, k=k
    )

    # Filter by score threshold
    filtered = [(doc, score) for doc, score in results if score >= score_threshold]

    logger.info(
        "Similarity search: '%s' → %d/%d results above threshold %.2f",
        query[:80],
        len(filtered),
        len(results),
        score_threshold,
    )

    return filtered
