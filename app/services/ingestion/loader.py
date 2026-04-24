"""
app/services/ingestion/loader.py
---------------------------------
Document loading layer.

Supports:
  - PDF     (.pdf)  via PyPDFLoader
  - Markdown (.md)  via UnstructuredMarkdownLoader
  - Plain Text (.txt) via TextLoader
  - Directory bulk-load via DirectoryLoader with recursive glob patterns

Design pattern: Strategy — each loader is registered against a file extension,
allowing new document types to be added without touching downstream code.
"""

import logging
from pathlib import Path
from typing import List

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

from app.core.exceptions import DocumentLoadError

logger = logging.getLogger(__name__)

# Extension-to-loader-class mapping (Strategy pattern)
# TextLoader handles both .txt and .md — pure Python, zero native dependencies.
# PyPDFLoader handles .pdf via pypdf (pure Python).
LOADER_REGISTRY: dict = {
    ".pdf": PyPDFLoader,
    ".md": TextLoader,
    ".txt": TextLoader,
}


def load_single_document(file_path: str | Path) -> List[Document]:
    """
    Load a single document file and return a list of LangChain Document objects.

    Args:
        file_path: Absolute or relative path to the document.

    Returns:
        List of Document objects with populated metadata.

    Raises:
        DocumentLoadError: If the file extension is unsupported or load fails.
    """
    path = Path(file_path)

    if not path.exists():
        raise DocumentLoadError(f"File not found: {path}")

    suffix = path.suffix.lower()
    loader_cls = LOADER_REGISTRY.get(suffix)

    if loader_cls is None:
        raise DocumentLoadError(
            f"Unsupported file type '{suffix}'. "
            f"Supported types: {list(LOADER_REGISTRY.keys())}"
        )

    try:
        logger.info("Loading document: %s", path.name)
        loader = loader_cls(str(path))
        documents = loader.load()

        # Enrich metadata
        for doc in documents:
            doc.metadata.setdefault("source", str(path))
            doc.metadata.setdefault("file_name", path.name)
            doc.metadata.setdefault("file_type", suffix)

        logger.info("Loaded %d page(s) from: %s", len(documents), path.name)
        return documents

    except Exception as exc:
        raise DocumentLoadError(
            f"Failed to load '{path.name}': {exc}"
        ) from exc


def load_documents_from_directory(
    directory_path: str | Path,
    glob_pattern: str = "**/*",
    recursive: bool = True,
) -> List[Document]:
    """
    Recursively load all supported documents from a directory.

    Args:
        directory_path: Root directory containing enterprise documents.
        glob_pattern:   Glob filter (default: all files recursively).
        recursive:      Whether to traverse subdirectories.

    Returns:
        Flat list of Document objects from all loaded files.

    Raises:
        DocumentLoadError: If the directory doesn't exist or loading fails.
    """
    directory = Path(directory_path)

    if not directory.is_dir():
        raise DocumentLoadError(f"Directory not found: {directory}")

    all_documents: List[Document] = []
    failed_files: List[str] = []

    # Collect all files matching supported extensions
    supported_extensions = list(LOADER_REGISTRY.keys())
    files = [
        f for f in directory.rglob("*") if f.suffix.lower() in supported_extensions
    ] if recursive else [
        f for f in directory.glob("*") if f.suffix.lower() in supported_extensions
    ]

    if not files:
        logger.warning("No supported documents found in: %s", directory)
        return []

    logger.info("Found %d document(s) in: %s", len(files), directory)

    for file_path in files:
        try:
            docs = load_single_document(file_path)
            all_documents.extend(docs)
        except DocumentLoadError as exc:
            logger.error("Skipping file due to error — %s", exc)
            failed_files.append(str(file_path))

    if failed_files:
        logger.warning(
            "Failed to load %d file(s): %s", len(failed_files), failed_files
        )

    logger.info(
        "Total documents loaded: %d from %d file(s)",
        len(all_documents),
        len(files) - len(failed_files),
    )
    return all_documents
