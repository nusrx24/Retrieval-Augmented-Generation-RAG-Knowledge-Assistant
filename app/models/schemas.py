"""
app/models/schemas.py
-----------------------
Pydantic v2 request/response models.

All API surface types are defined here. Strict mode is enabled
to prevent silent type coercions at the boundary.
"""

from typing import Any, List, Optional
from pydantic import BaseModel, Field, ConfigDict


# ---------------------------------------------------------------------------
# Query Endpoint
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    """Payload for POST /query."""
    model_config = ConfigDict(strict=True)

    user_query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The natural language question to answer.",
        examples=["What is the refund policy for enterprise licenses?"],
    )
    k: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Number of document chunks to retrieve from FAISS.",
    )
    score_threshold: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Minimum cosine relevance score for retrieved chunks.",
    )


class SourceDocument(BaseModel):
    """Metadata for a single source chunk used to generate the answer."""
    source: str
    chunk_index: int
    page: Optional[int] = None
    relevance_score: float


class QueryResponse(BaseModel):
    """Response shape for POST /query."""
    answer: str
    sources: List[SourceDocument]
    total_sources: int

    @classmethod
    def from_generation_result(cls, result: dict[str, Any]) -> "QueryResponse":
        sources = [SourceDocument(**s) for s in result.get("sources", [])]
        return cls(
            answer=result["answer"],
            sources=sources,
            total_sources=len(sources),
        )


# ---------------------------------------------------------------------------
# Ingest Endpoint
# ---------------------------------------------------------------------------

class IngestResponse(BaseModel):
    """Response shape for POST /ingest."""
    message: str
    files_queued: int
    status: str = "processing"


# ---------------------------------------------------------------------------
# Health Endpoint
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    """Response shape for GET /health."""
    status: str
    vector_store_loaded: bool
    llm_model: str
    embedding_model: str


# ---------------------------------------------------------------------------
# Generic Error
# ---------------------------------------------------------------------------

class ErrorResponse(BaseModel):
    """Standardised error response body."""
    error: str
    detail: Optional[str] = None
