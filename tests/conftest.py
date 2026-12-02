"""
Pytest configuration and fixtures.
"""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock

from haystack import Document
from haystack_research.config import Settings
from haystack_research.llm.router import LLMRouter, RouterConfig
from haystack_research.pipelines.components.retrievers import HybridRetriever


@pytest.fixture(scope="session")
def event_loop():
    """Create event loop for async tests."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def mock_settings():
    """Mock settings for testing."""
    return Settings(
        app_name="test",
        environment="test",
        debug=True,
        database_url="postgresql://test:test@localhost/test",
        redis_url="redis://localhost:6379/0",
        qdrant_url="http://localhost:6333",
    )


@pytest.fixture
def sample_documents():
    """Sample documents for testing."""
    return [
        Document(
            id="doc1",
            content="This is a test document about machine learning.",
            meta={"source": "test", "paper_id": "paper1"},
        ),
        Document(
            id="doc2",
            content="Another document about deep learning and neural networks.",
            meta={"source": "test", "paper_id": "paper2"},
        ),
        Document(
            id="doc3",
            content="A third document discussing transformers and attention mechanisms.",
            meta={"source": "test", "paper_id": "paper3"},
        ),
    ]


@pytest.fixture
def mock_document_store():
    """Mock document store."""
    store = MagicMock()

    async def mock_embedding_retrieval(query_embedding, top_k=10, filters=None, embedding_field="embedding"):
        return []

    async def mock_sparse_embedding_retrieval(query_sparse_embedding, top_k=10, filters=None):
        return []

    store.embedding_retrieval = mock_embedding_retrieval
    store.sparse_embedding_retrieval = mock_sparse_embedding_retrieval
    store.write_documents = MagicMock()
    store.get_document_by_id = MagicMock(return_value=None)
    store.filter_documents = MagicMock(return_value=[])

    return store


@pytest.fixture
def mock_llm_router():
    """Mock LLM router."""
    router = MagicMock(spec=LLMRouter)
    router.route = AsyncMock()
    router.stream_route = AsyncMock()
    router.close = AsyncMock()
    return router


@pytest.fixture
def mock_retriever():
    """Mock hybrid retriever."""
    retriever = MagicMock(spec=HybridRetriever)
    retriever.run = MagicMock(return_value={"documents": []})
    return retriever


@pytest.fixture
def sample_research_question():
    """Sample research question."""
    return "What are the latest advances in transformer architectures for language modeling?"


@pytest.fixture
def sample_context():
    """Sample context for research."""
    return {
        "domain": "machine learning",
        "focus_areas": ["transformers", "attention mechanisms", "efficiency"],
        "time_range": "2023-2024",
    }


# Async test helpers
@pytest.fixture
def async_mock():
    """Create an async mock."""
    return AsyncMock()


# Test markers
def pytest_configure(config):
    config.addinivalue_line("markers", "unit: Unit tests")
    config.addinivalue_line("markers", "integration: Integration tests")
    config.addinivalue_line("markers", "slow: Slow tests")
    config.addinivalue_line("markers", "requires_api: Tests requiring API keys")


# Custom assertions
def assert_documents_equal(doc1: Document, doc2: Document):
    """Assert two documents are equal."""
    assert doc1.id == doc2.id
    assert doc1.content == doc2.content
    assert doc1.meta == doc2.meta
    assert doc1.embedding == doc2.embedding