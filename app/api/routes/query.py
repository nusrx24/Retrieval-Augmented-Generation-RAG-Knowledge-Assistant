"""
app/api/routes/query.py
------------------------
POST /query — Accepts a natural language question, runs the full RAG
pipeline, and returns the generated answer with source attribution.
"""

import logging

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.core.exceptions import (
    InsufficientContextError,
    LLMGenerationError,
    VectorStoreNotFoundError,
    http_internal_error,
    http_not_found,
    http_service_unavailable,
)
from app.models.schemas import QueryRequest, QueryResponse
from app.services.generation.llm_chain import generate_answer

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/query", tags=["Query"])


@router.post(
    "",
    response_model=QueryResponse,
    summary="Answer a question using the RAG pipeline",
    responses={
        404: {"description": "Vector store not found — ingest documents first"},
        503: {"description": "LLM generation failed"},
    },
)
async def query_endpoint(request: QueryRequest) -> QueryResponse:
    """
    Execute the full RAG pipeline:
      1. FAISS semantic search → top-k relevant chunks
      2. Context-augmented prompt construction
      3. LLM completion via ChatOpenAI
      4. Structured response with answer + sources
    """
    logger.info(
        "Query received: '%s' (k=%d, threshold=%.2f)",
        request.user_query[:80],
        request.k,
        request.score_threshold,
    )

    try:
        result = generate_answer(
            query=request.user_query,
            k=request.k,
            score_threshold=request.score_threshold,
        )
        return QueryResponse.from_generation_result(result)

    except VectorStoreNotFoundError as exc:
        raise http_not_found(str(exc))

    except InsufficientContextError as exc:
        # Return a graceful response rather than a hard 4xx
        logger.warning("Insufficient context: %s", exc)
        return QueryResponse(
            answer="Insufficient context to formulate an answer.",
            sources=[],
            total_sources=0,
        )

    except LLMGenerationError as exc:
        logger.error("LLM generation error: %s", exc)
        raise http_service_unavailable(str(exc))

    except Exception as exc:
        logger.exception("Unexpected error during query: %s", exc)
        raise http_internal_error(f"Unexpected internal error: {exc}")
