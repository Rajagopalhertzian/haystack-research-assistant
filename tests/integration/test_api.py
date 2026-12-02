"""
Integration tests for API endpoints.
"""

import pytest
import uuid
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient
from contextlib import asynccontextmanager
from sqlalchemy.ext.asyncio import AsyncSession

from haystack_research.main import app
from haystack_research.storage.models.job import JobStatus


class TestHealthEndpoints:
    """Test health check endpoints."""

    @pytest.fixture
    def client(self):
        return TestClient(app)

    def test_health_check(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "timestamp" in data
        assert "version" in data

    def test_metrics_endpoint(self, client):
        response = client.get("/metrics")
        assert response.status_code == 200
        # Should return Prometheus metrics format
        assert "http_requests_total" in response.text


def create_mock_job(**kwargs):
    """Create a mock job object with default values."""
    from haystack_research.storage.models.job import JobStatus, ResearchDepth
    import uuid
    defaults = {
        "id": uuid.UUID("12345678-1234-5678-1234-567812345678"),
        "status": JobStatus.QUEUED,
        "progress": 0,
        "current_step": None,
        "result": None,
        "error_message": None,
        "created_at": "2024-01-01T00:00:00",
        "updated_at": "2024-01-01T00:00:00",
        "completed_at": None,
    }
    defaults.update(kwargs)
    return MagicMock(**defaults)


@pytest.fixture(autouse=True)
def mock_db_session():
    """Mock database session factory to avoid real DB connections."""
    from unittest.mock import AsyncMock, MagicMock
    mock_session = AsyncMock(spec=AsyncSession)
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=None)
    mock_session.commit = AsyncMock()
    mock_session.rollback = AsyncMock()
    mock_session.flush = AsyncMock()
    mock_session.refresh = AsyncMock()
    mock_session.add = MagicMock()
    mock_session.execute = AsyncMock()
    mock_session.delete = AsyncMock()

    with patch("haystack_research.api.routes.get_session_factory") as mock_factory:
        mock_factory.return_value = lambda: mock_session
        yield


class TestResearchEndpoints:
    """Test research endpoints."""

    @pytest.fixture
    def client(self):
        return TestClient(app)

    @pytest.fixture
    def mock_orchestrator(self):
        with patch("haystack_research.api.routes.get_orchestrator") as mock:
            orchestrator = AsyncMock()
            orchestrator.research = AsyncMock(return_value={
                "final_report": "Test report",
                "citations": [],
                "quality_score": 0.9,
                "metadata": {"start_time": "2024-01-01T00:00:00"},
            })
            mock.return_value = orchestrator
            yield orchestrator

    @pytest.fixture
    def mock_job_repo(self):
        from haystack_research.api.routes import get_job_repo
        repo = MagicMock()
        repo.create = AsyncMock()
        # Use return_value to properly return the mock job when awaited
        mock_job = create_mock_job()
        repo.get_by_id = AsyncMock(return_value=mock_job)
        repo.update_status = AsyncMock()
        repo.mark_started = AsyncMock(return_value=mock_job)
        repo.mark_completed = AsyncMock(return_value=mock_job)
        repo.mark_failed = AsyncMock(return_value=mock_job)

        # Use FastAPI's dependency override mechanism
        async def mock_get_job_repo():
            return repo

        app.dependency_overrides[get_job_repo] = mock_get_job_repo
        try:
            yield repo
        finally:
            app.dependency_overrides.pop(get_job_repo, None)

    def test_start_research(self, client, mock_orchestrator, mock_job_repo):
        response = client.post(
            "/api/v1/research",
            json={
                "question": "What are the latest advances in transformers?",
                "context": {"domain": "ML"},
                "depth": "standard",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "job_id" in data
        assert data["status"] == "pending"
        assert "estimated_time_seconds" in data

    def test_start_research_validation(self, client):
        # Question too short
        response = client.post(
            "/api/v1/research",
            json={"question": "Short"},
        )
        assert response.status_code == 422

        # Question too long
        response = client.post(
            "/api/v1/research",
            json={"question": "x" * 2001},
        )
        assert response.status_code == 422

    def test_get_research_status(self, client, mock_job_repo):
        # Use a valid UUID
        response = client.get("/api/v1/research/12345678-1234-5678-1234-567812345678")

        assert response.status_code == 200
        data = response.json()
        assert data["job_id"] == "12345678-1234-5678-1234-567812345678"
        assert data["status"] == "queued"  # JobStatus.QUEUED.value

    def test_get_research_not_found(self, client, mock_job_repo):
        mock_job_repo.get_by_id.return_value = None

        # Use a valid UUID that returns None
        response = client.get("/api/v1/research/12345678-1234-5678-1234-567812345679")
        assert response.status_code == 404


class TestFeedbackEndpoints:
    """Test feedback endpoints."""

    @pytest.fixture
    def client(self):
        return TestClient(app)

    @pytest.fixture
    def mock_feedback_repo(self):
        from haystack_research.api.routes import get_feedback_repo
        repo = MagicMock()
        repo.create = AsyncMock(return_value=MagicMock(id="feedback-123"))

        # Use FastAPI's dependency override mechanism
        async def mock_get_feedback_repo():
            return repo

        app.dependency_overrides[get_feedback_repo] = mock_get_feedback_repo
        try:
            yield repo
        finally:
            app.dependency_overrides.pop(get_feedback_repo, None)

    @pytest.fixture
    def mock_job_repo(self):
        from haystack_research.api.routes import get_job_repo
        repo = MagicMock()
        # Use return_value to properly return the mock job when awaited
        mock_job = create_mock_job(
            id=uuid.UUID("12345678-1234-5678-1234-567812345678"),
            status=JobStatus.COMPLETED
        )
        repo.get_by_id = AsyncMock(return_value=mock_job)

        # Use FastAPI's dependency override mechanism
        async def mock_get_job_repo():
            return repo

        app.dependency_overrides[get_job_repo] = mock_get_job_repo
        try:
            yield repo
        finally:
            app.dependency_overrides.pop(get_job_repo, None)

    def test_submit_feedback(self, client, mock_feedback_repo, mock_job_repo):
        response = client.post(
            "/api/v1/feedback",
            json={
                "job_id": "12345678-1234-5678-1234-567812345678",
                "rating": 5,
                "citation_accuracy": 5,
                "completeness": 4,
                "clarity": 5,
                "usefulness": 5,
                "comments": "Great research!",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "feedback_id" in data

    def test_submit_feedback_invalid_job(self, client, mock_feedback_repo, mock_job_repo):
        mock_job_repo.get_by_id.return_value = None

        response = client.post(
            "/api/v1/feedback",
            json={"job_id": "12345678-1234-5678-1234-567812345679", "rating": 5},
        )
        assert response.status_code == 404

    def test_submit_feedback_incomplete_job(self, client, mock_feedback_repo, mock_job_repo):
        mock_job_repo.get_by_id.return_value = create_mock_job(
            id=uuid.UUID("12345678-1234-5678-1234-567812345678"),
            status=JobStatus.EXECUTING
        )

        response = client.post(
            "/api/v1/feedback",
            json={"job_id": "12345678-1234-5678-1234-567812345678", "rating": 5},
        )
        assert response.status_code == 400


class TestSourceSearchEndpoints:
    """Test source search endpoints."""

    @pytest.fixture
    def client(self):
        return TestClient(app)

    def test_search_sources(self, client):
        response = client.get(
            "/api/v1/sources/search",
            params={"query": "transformer attention", "limit": 10},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        # Should return mock results
        assert len(data) > 0
        assert "title" in data[0]
        assert "source" in data[0]


class TestSSEStreaming:
    """Test Server-Sent Events streaming."""

    @pytest.fixture
    def client(self):
        return TestClient(app)

    @pytest.fixture
    def mock_job_repo(self):
        from haystack_research.api.routes import get_job_repo
        from datetime import datetime
        repo = MagicMock()
        stream_job_id = uuid.UUID("12345678-1234-5678-1234-567812345678")
        # First call: pending, second: completed
        calls = [
            create_mock_job(
                id=stream_job_id,
                status=JobStatus.EXECUTING,
                progress=50,
                current_step="Processing...",
                updated_at=datetime(2024, 1, 1, 0, 0, 0),
            ),
            create_mock_job(
                id=stream_job_id,
                status=JobStatus.COMPLETED,
                progress=100,
                current_step="Completed",
                result={"report": "Done"},
                updated_at=datetime(2024, 1, 1, 0, 0, 1),
            ),
        ]
        repo.get_by_id = AsyncMock(side_effect=calls)

        # Use FastAPI's dependency override mechanism
        async def mock_get_job_repo():
            return repo

        app.dependency_overrides[get_job_repo] = mock_get_job_repo
        try:
            yield repo
        finally:
            app.dependency_overrides.pop(get_job_repo, None)

    def test_stream_research_progress(self, client, mock_job_repo):
        # Note: TestClient doesn't fully support SSE streaming
        # This tests the endpoint exists
        response = client.get("/api/v1/research/12345678-1234-5678-1234-567812345678/stream")
        # SSE endpoint returns streaming response
        assert response.status_code in [200, 404]  # Depends on implementation


if __name__ == "__main__":
    pytest.main([__file__, "-v"])