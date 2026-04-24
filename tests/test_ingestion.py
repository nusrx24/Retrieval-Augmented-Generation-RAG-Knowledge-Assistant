"""
tests/test_ingestion.py
------------------------
Phase 1 & 2 Validation — Loader + Chunker pipeline.
Run: pytest tests/test_ingestion.py -v
"""

import os
import tempfile
from pathlib import Path

import pytest

from app.services.ingestion.loader import load_single_document, load_documents_from_directory
from app.services.ingestion.chunker import chunk_documents


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_txt_file(tmp_path: Path) -> Path:
    """Create a temporary .txt file with enough content to produce multiple chunks."""
    content = (
        "This is a sample enterprise documentation file.\n\n"
        "Section 1: Introduction\n"
        "The knowledge assistant processes documents and provides accurate answers.\n\n"
        "Section 2: Refund Policy\n"
        "Enterprise licenses are eligible for a full refund within 30 days of purchase.\n"
        "After 30 days, partial refunds may be issued at the discretion of management.\n\n"
        "Section 3: Technical Support\n"
        "Technical support is available 24/7 via the support portal.\n"
        "Priority SLA tickets are resolved within 4 hours.\n"
    ) * 10  # Repeat to ensure chunking produces multiple chunks

    file = tmp_path / "sample_doc.txt"
    file.write_text(content, encoding="utf-8")
    return file


@pytest.fixture
def sample_directory(tmp_path: Path, sample_txt_file: Path) -> Path:
    """Create a directory with sample documents."""
    return tmp_path


# ---------------------------------------------------------------------------
# Loader Tests
# ---------------------------------------------------------------------------

class TestLoader:
    def test_load_single_txt_file_returns_documents(self, sample_txt_file):
        docs = load_single_document(sample_txt_file)
        assert isinstance(docs, list)
        assert len(docs) >= 1, "Should load at least one Document"

    def test_loaded_document_has_metadata(self, sample_txt_file):
        docs = load_single_document(sample_txt_file)
        for doc in docs:
            assert "source" in doc.metadata
            assert "file_name" in doc.metadata
            assert "file_type" in doc.metadata
            assert doc.metadata["file_type"] == ".txt"

    def test_load_nonexistent_file_raises(self):
        from app.core.exceptions import DocumentLoadError
        with pytest.raises(DocumentLoadError, match="File not found"):
            load_single_document("/nonexistent/path/file.txt")

    def test_unsupported_extension_raises(self, tmp_path):
        from app.core.exceptions import DocumentLoadError
        bad_file = tmp_path / "data.csv"
        bad_file.write_text("col1,col2\n1,2\n")
        with pytest.raises(DocumentLoadError, match="Unsupported file type"):
            load_single_document(bad_file)

    def test_load_from_directory_returns_documents(self, sample_directory):
        docs = load_documents_from_directory(sample_directory)
        assert isinstance(docs, list)
        assert len(docs) >= 1

    def test_empty_directory_returns_empty_list(self, tmp_path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        docs = load_documents_from_directory(empty_dir)
        assert docs == []

    def test_load_missing_directory_raises(self):
        from app.core.exceptions import DocumentLoadError
        with pytest.raises(DocumentLoadError, match="Directory not found"):
            load_documents_from_directory("/nonexistent/directory")


# ---------------------------------------------------------------------------
# Chunker Tests
# ---------------------------------------------------------------------------

class TestChunker:
    def test_chunks_produced_from_documents(self, sample_txt_file):
        docs = load_single_document(sample_txt_file)
        chunks = chunk_documents(docs)
        assert len(chunks) >= 1, "Should produce at least one chunk"

    def test_chunk_sizes_are_bounded(self, sample_txt_file):
        from app.core.config import get_settings
        settings = get_settings()
        docs = load_single_document(sample_txt_file)
        chunks = chunk_documents(docs)
        for chunk in chunks:
            # Allow small overflow due to separator boundaries
            assert len(chunk.page_content) <= settings.chunk_size * 1.1

    def test_chunks_have_chunk_index_metadata(self, sample_txt_file):
        docs = load_single_document(sample_txt_file)
        chunks = chunk_documents(docs)
        for chunk in chunks:
            assert "chunk_index" in chunk.metadata

    def test_chunk_index_is_sequential(self, sample_txt_file):
        docs = load_single_document(sample_txt_file)
        chunks = chunk_documents(docs)
        indices = [c.metadata["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_empty_document_list_returns_empty(self):
        result = chunk_documents([])
        assert result == []
