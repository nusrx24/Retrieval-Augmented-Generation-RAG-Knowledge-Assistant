"""
tests/conftest.py
------------------
Shared pytest fixtures providing a mocked Settings instance
so tests that don't need a real OpenAI key can run in isolation.
"""

import os
import pytest


@pytest.fixture(autouse=True)
def mock_settings_env(tmp_path, monkeypatch):
    """
    Set environment variables so pydantic-settings picks them up
    without needing a real .env file. This is the correct approach
    when pydantic-settings pulls from env directly.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy-key-for-unit-tests")
    monkeypatch.setenv("LLM_MODEL_NAME", "gpt-4o-mini")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.0")
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", "text-embedding-3-small")
    monkeypatch.setenv("CHUNK_SIZE", "500")
    monkeypatch.setenv("CHUNK_OVERLAP", "100")
    monkeypatch.setenv("RAW_DOCS_PATH", str(tmp_path / "raw_docs"))
    monkeypatch.setenv("VECTOR_STORE_PATH", str(tmp_path / "vector_store"))
    monkeypatch.setenv("FAISS_INDEX_NAME", "test_index")
    monkeypatch.setenv("API_HOST", "0.0.0.0")
    monkeypatch.setenv("API_PORT", "8000")
    monkeypatch.setenv("LOG_LEVEL", "info")

    # Clear the lru_cache so the next get_settings() call rebuilds with new env
    from app.core.config import get_settings
    get_settings.cache_clear()

    yield

    # Cleanup: clear cache again after test
    from app.core.config import get_settings
    get_settings.cache_clear()
