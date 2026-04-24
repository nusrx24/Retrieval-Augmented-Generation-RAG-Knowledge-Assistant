"""
app/api/routes/ingest.py
-------------------------
POST /ingest — Triggers document ingestion asynchronously.

Uses FastAPI BackgroundTasks so the HTTP response is returned
immediately (202 Accepted) while heavy I/O runs in the background,
preventing client timeouts on large document corpora.

Supports:
  - Bulk directory ingest (default: reads from RAW_DOCS_PATH)
  - Single-file upload via multipart/form-data
"""

import logging
from pathlib import Path

import aiofiles
from fastapi import APIRouter, BackgroundTasks, File, Form, UploadFile
from fastapi import status as http_status

from app.core.config import get_settings
from app.core.exceptions import (
    ChunkingError,
    DocumentLoadError,
    EmbeddingGenerationError,
    VectorStoreWriteError,
    http_internal_error,
    http_unprocessable,
)
from app.models.schemas import IngestResponse
from app.services.ingestion.chunker import chunk_documents
from app.services.ingestion.loader import (
    load_documents_from_directory,
    load_single_document,
)
from app.services.retrieval.faiss_store import build_and_persist_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ingest", tags=["Ingestion"])


# ---------------------------------------------------------------------------
# Background task: full directory ingest
# ---------------------------------------------------------------------------

def _run_directory_ingest(directory_path: str) -> None:
    """Background task: load → chunk → embed → persist all docs in directory."""
    try:
        logger.info("Background ingest started for: %s", directory_path)
        documents = load_documents_from_directory(directory_path)

        if not documents:
            logger.warning("No documents found in: %s", directory_path)
            return

        chunks = chunk_documents(documents)
        build_and_persist_store(chunks)
        logger.info("Background ingest complete. %d chunks indexed.", len(chunks))

    except (DocumentLoadError, ChunkingError, EmbeddingGenerationError, VectorStoreWriteError) as exc:
        logger.error("Ingest pipeline error: %s", exc)
    except Exception as exc:
        logger.exception("Unexpected ingest error: %s", exc)


# ---------------------------------------------------------------------------
# Background task: single file ingest
# ---------------------------------------------------------------------------

def _run_file_ingest(file_path: str) -> None:
    """Background task: load → chunk → embed → persist a single uploaded file."""
    try:
        logger.info("Background file ingest started: %s", file_path)
        documents = load_single_document(file_path)
        chunks = chunk_documents(documents)
        build_and_persist_store(chunks)
        logger.info("File ingest complete. %d chunks indexed.", len(chunks))
    except Exception as exc:
        logger.exception("File ingest error: %s", exc)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/directory",
    response_model=IngestResponse,
    status_code=http_status.HTTP_202_ACCEPTED,
    summary="Ingest all documents from the configured raw_docs directory",
)
async def ingest_directory(
    background_tasks: BackgroundTasks,
) -> IngestResponse:
    """
    Trigger async ingestion of all supported documents in RAW_DOCS_PATH.
    Returns 202 immediately; indexing runs in the background.
    """
    settings = get_settings()
    raw_docs_path = str(settings.get_raw_docs_path())

    # Count files for feedback (non-blocking)
    supported = {".pdf", ".md", ".txt"}
    file_count = sum(
        1 for f in Path(raw_docs_path).rglob("*") if f.suffix.lower() in supported
    )

    if file_count == 0:
        raise http_unprocessable(
            f"No supported documents found in '{raw_docs_path}'. "
            "Add .pdf, .md, or .txt files and retry."
        )

    background_tasks.add_task(_run_directory_ingest, raw_docs_path)

    return IngestResponse(
        message=f"Ingestion started for directory: {raw_docs_path}",
        files_queued=file_count,
        status="processing",
    )


@router.post(
    "/upload",
    response_model=IngestResponse,
    status_code=http_status.HTTP_202_ACCEPTED,
    summary="Upload and ingest a single document file",
)
async def ingest_upload(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Document file (.pdf, .md, .txt)"),
) -> IngestResponse:
    """
    Accept a single file upload and trigger async ingestion.
    File is saved to RAW_DOCS_PATH before background processing begins.
    """
    settings = get_settings()
    raw_docs_path = settings.get_raw_docs_path()

    allowed_ext = {".pdf", ".md", ".txt"}
    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in allowed_ext:
        raise http_unprocessable(
            f"File type '{suffix}' is not supported. Allowed: {list(allowed_ext)}"
        )

    # Save uploaded file to raw_docs directory
    save_path = raw_docs_path / (file.filename or "uploaded_document")
    try:
        async with aiofiles.open(save_path, "wb") as out_file:
            content = await file.read()
            await out_file.write(content)
    except Exception as exc:
        raise http_internal_error(f"Failed to save uploaded file: {exc}")

    background_tasks.add_task(_run_file_ingest, str(save_path))

    return IngestResponse(
        message=f"File '{file.filename}' uploaded and queued for ingestion.",
        files_queued=1,
        status="processing",
    )
