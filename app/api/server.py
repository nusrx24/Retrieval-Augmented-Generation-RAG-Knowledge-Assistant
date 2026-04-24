"""
app/api/server.py
------------------
FastAPI application factory with:
  - Lifespan events (startup: load FAISS index, shutdown: cleanup)
  - Global exception handlers for domain-specific errors
  - CORS middleware (configure origins for production)
  - Structured JSON logging setup
  - OpenAPI metadata
"""

import logging
import sys
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import ingest, query
from app.core.config import get_settings
from app.core.exceptions import (
    RAGBaseException,
    VectorStoreNotFoundError,
)
from app.models.schemas import HealthResponse
from app.services.retrieval.faiss_store import load_store, get_store

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan: startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    """
    FastAPI lifespan context manager.
    Startup: attempt to load persisted FAISS index into memory.
    Shutdown: log graceful exit.
    """
    settings = get_settings()
    logger.info("=== RAG Knowledge Assistant starting ===")
    logger.info("LLM model: %s | Embedding: %s", settings.llm_model_name, settings.embedding_model_name)

    try:
        load_store()
        logger.info("FAISS vector store loaded successfully.")
    except VectorStoreNotFoundError:
        logger.warning(
            "No FAISS index found on disk. "
            "Vector store will be available after POST /ingest is called."
        )

    yield  # Application runs

    logger.info("=== RAG Knowledge Assistant shutting down ===")


# ---------------------------------------------------------------------------
# Application Factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="RAG Knowledge Assistant",
        description=(
            "Enterprise-grade Retrieval-Augmented Generation API. "
            "Ingest documents via POST /ingest, then query via POST /query."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ---- CORS ----
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Restrict to specific origins in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ---- Global Exception Handlers ----
    @app.exception_handler(RAGBaseException)
    async def rag_exception_handler(request: Request, exc: RAGBaseException) -> JSONResponse:
        logger.error("RAG pipeline error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"error": "InternalServerError", "detail": str(exc)},
        )

    # ---- Routers ----
    app.include_router(query.router)
    app.include_router(ingest.router)

    # ---- Health Check ----
    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health_check() -> HealthResponse:
        """Returns application health and vector store status."""
        cfg = get_settings()
        try:
            get_store()
            store_loaded = True
        except VectorStoreNotFoundError:
            store_loaded = False

        return HealthResponse(
            status="healthy",
            vector_store_loaded=store_loaded,
            llm_model=cfg.llm_model_name,
            embedding_model=cfg.embedding_model_name,
        )

    @app.get("/", tags=["System"], include_in_schema=False)
    async def root():
        return {
            "service": "RAG Knowledge Assistant",
            "version": "1.0.0",
            "docs": "/docs",
        }

    return app
