"""
app/services/ingestion/chunker.py
----------------------------------
Text splitting layer.

Uses RecursiveCharacterTextSplitter — the production-standard splitter
that respects natural text boundaries (paragraphs → sentences → words)
before falling back to hard character splits.

Chunk size and overlap are sourced from `core.config` ensuring
zero hard-coded values in this module.
"""

import logging
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import get_settings
from app.core.exceptions import ChunkingError

logger = logging.getLogger(__name__)


def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Split a list of Documents into semantically bounded chunks.

    Strategy: RecursiveCharacterTextSplitter attempts splits at:
      ["\\n\\n", "\\n", " ", ""]
    This ensures paragraph → sentence → word level fallbacks.

    Args:
        documents: Raw LangChain Document objects from the loader layer.

    Returns:
        List of chunked Document objects with inherited metadata and
        an additional `chunk_index` metadata field.

    Raises:
        ChunkingError: If splitting fails for any document.
    """
    if not documents:
        logger.warning("chunk_documents received an empty document list.")
        return []

    settings = get_settings()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
        is_separator_regex=False,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    try:
        chunks = splitter.split_documents(documents)
    except Exception as exc:
        raise ChunkingError(f"Failed to split documents: {exc}") from exc

    # Annotate each chunk with its positional index per source
    source_counters: dict[str, int] = {}
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        idx = source_counters.get(source, 0)
        chunk.metadata["chunk_index"] = idx
        source_counters[source] = idx + 1

    logger.info(
        "Chunked %d document(s) → %d chunks (chunk_size=%d, overlap=%d)",
        len(documents),
        len(chunks),
        settings.chunk_size,
        settings.chunk_overlap,
    )

    return chunks
