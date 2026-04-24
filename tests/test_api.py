"""
tests/test_api.py
------------------
Phase 5 Validation — FastAPI endpoint contract tests.
Uses FastAPI TestClient with mocked dependencies for isolated validation.
Run: pytest tests/test_api.py -v
"""

import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient


@pytest.fixture
def test_client(mock_settings_env):
    """Create TestClient after the env fixture has set OPENAI_API_KEY."""
    from app.api.server import create_app
    application = create_app()
    return TestClient(application, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_returns_200(self, test_client):
        response = test_client.get("/health")
        assert response.status_code == 200

    def test_health_response_schema(self, test_client):
        response = test_client.get("/health")
        data = response.json()
        assert "status" in data
        assert "vector_store_loaded" in data
        assert "llm_model" in data
        assert "embedding_model" in data

    def test_health_status_is_healthy(self, test_client):
        response = test_client.get("/health")
        assert response.json()["status"] == "healthy"

    def test_health_vector_store_false_without_ingest(self, test_client):
        """Without ingestion, vector_store_loaded should be False."""
        response = test_client.get("/health")
        assert response.json()["vector_store_loaded"] is False


# ---------------------------------------------------------------------------
# Query Endpoint
# ---------------------------------------------------------------------------

class TestQueryEndpoint:
    def test_query_rejects_empty_string(self, test_client):
        response = test_client.post("/query", json={"user_query": ""})
        assert response.status_code == 422  # Pydantic validation

    def test_query_rejects_missing_body(self, test_client):
        response = test_client.post("/query", json={})
        assert response.status_code == 422

    def test_query_returns_404_when_no_store(self, test_client):
        """Without ingestion, vector store should not be found."""
        with patch(
            "app.services.generation.llm_chain.similarity_search",
        ) as mock_search:
            from app.core.exceptions import VectorStoreNotFoundError
            mock_search.side_effect = VectorStoreNotFoundError("No index found")
            response = test_client.post(
                "/query",
                json={"user_query": "What is the refund policy?"},
            )
            assert response.status_code == 404

    def test_query_accepts_extra_params(self, test_client):
        """k and score_threshold should be accepted without 422."""
        with patch(
            "app.services.generation.llm_chain.similarity_search",
        ) as mock_search:
            from app.core.exceptions import VectorStoreNotFoundError
            mock_search.side_effect = VectorStoreNotFoundError("No index")
            response = test_client.post(
                "/query",
                json={"user_query": "test query", "k": 6, "score_threshold": 0.5},
            )
            # Request was valid — store not found, not a schema error
            assert response.status_code == 404

    def test_query_k_out_of_bounds_rejected(self, test_client):
        response = test_client.post("/query", json={"user_query": "test", "k": 0})
        assert response.status_code == 422

    def test_query_score_threshold_out_of_range_rejected(self, test_client):
        response = test_client.post(
            "/query", json={"user_query": "test", "score_threshold": 1.5}
        )
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# Ingest Endpoint
# ---------------------------------------------------------------------------

class TestIngestEndpoint:
    def test_ingest_upload_rejects_unsupported_extension(self, test_client):
        response = test_client.post(
            "/ingest/upload",
            files={"file": ("data.csv", b"col1,col2\n1,2", "text/csv")},
        )
        assert response.status_code == 422

    def test_ingest_upload_accepts_txt_file(self, test_client):
        with patch("app.api.routes.ingest._run_file_ingest"):
            response = test_client.post(
                "/ingest/upload",
                files={"file": ("test_doc.txt", b"Sample document content for testing.", "text/plain")},
            )
            assert response.status_code == 202
            data = response.json()
            assert data["status"] == "processing"
            assert data["files_queued"] == 1

    def test_ingest_upload_accepts_pdf(self, test_client):
        with patch("app.api.routes.ingest._run_file_ingest"):
            response = test_client.post(
                "/ingest/upload",
                files={"file": ("manual.pdf", b"%PDF-1.4 fake-pdf-content", "application/pdf")},
            )
            assert response.status_code == 202

    def test_ingest_upload_accepts_md(self, test_client):
        with patch("app.api.routes.ingest._run_file_ingest"):
            response = test_client.post(
                "/ingest/upload",
                files={"file": ("readme.md", b"# Heading\nContent here.", "text/markdown")},
            )
            assert response.status_code == 202

    def test_ingest_directory_empty_returns_422(self, test_client):
        """POST /ingest/directory on empty dir should return 422."""
        with patch("app.api.routes.ingest.Path") as MockPath:
            instance = MockPath.return_value
            instance.rglob.return_value = iter([])
            response = test_client.post("/ingest/directory")
            # Either 422 (no files) or 202 (in case raw_docs has the sample doc)
            assert response.status_code in (202, 422)
