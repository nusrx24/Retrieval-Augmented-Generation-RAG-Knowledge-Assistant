"""
app/core/exceptions.py
-----------------------
Custom exception hierarchy for the RAG pipeline.
Raising domain-specific exceptions allows FastAPI exception handlers
to return structured, machine-readable error responses.
"""

from fastapi import HTTPException, status


class RAGBaseException(Exception):
    """Base exception for all RAG pipeline errors."""
    pass


class DocumentLoadError(RAGBaseException):
    """Raised when a document cannot be loaded or parsed."""
    pass


class ChunkingError(RAGBaseException):
    """Raised when text splitting fails unexpectedly."""
    pass


class VectorStoreNotFoundError(RAGBaseException):
    """Raised when FAISS index is not on disk and no documents have been ingested."""
    pass


class VectorStoreWriteError(RAGBaseException):
    """Raised when serialising the FAISS index to disk fails."""
    pass


class EmbeddingGenerationError(RAGBaseException):
    """Raised when the embedding API call fails."""
    pass


class LLMGenerationError(RAGBaseException):
    """Raised when the chat completion API call fails or times out."""
    pass


class InsufficientContextError(RAGBaseException):
    """Raised when FAISS returns zero relevant documents for a query."""
    pass


# ------------------------------------------------------------------
# FastAPI HTTP exception factories
# ------------------------------------------------------------------

def http_not_found(detail: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)


def http_unprocessable(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=detail
    )


def http_internal_error(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=detail
    )


def http_service_unavailable(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail
    )
