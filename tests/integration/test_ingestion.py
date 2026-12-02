"""
Integration tests for Ingestion Pipelines.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
import json
import tempfile
import os

from haystack import Document
from haystack_research.pipelines.ingestion import (
    ArXivIngestionPipeline,
    PubMedIngestionPipeline,
    PatentIngestionPipeline,
    WebIngestionPipeline,
    LocalPDFIngestionPipeline,
    IngestionPipelineFactory,
)
from haystack_research.pipelines.components.chunkers import AcademicDocumentSplitter
from haystack_research.pipelines.components.embedders import MultiModalDocumentEmbedder


@pytest.fixture
def mock_chunker():
    """Mock chunker to avoid model loading."""
    chunker = MagicMock(spec=AcademicDocumentSplitter)
    # Return mock documents so chunks are created
    mock_docs = [
        Document(content=f"Chunk {i}", meta={"content_type": "text"}, id=f"chunk_{i}")
        for i in range(5)
    ]
    chunker.run = MagicMock(return_value={"documents": mock_docs})
    return chunker


@pytest.fixture
def mock_embedder():
    """Mock embedder to avoid model loading."""
    embedder = MagicMock(spec=MultiModalDocumentEmbedder)
    # Return documents with embeddings (same count as input)
    def mock_run(documents):
        for doc in documents:
            if not hasattr(doc, 'embedding') or doc.embedding is None:
                doc.embedding = [0.0] * 1024  # Mock embedding
        return {"documents": documents}
    embedder.run = MagicMock(side_effect=mock_run)
    return embedder


class TestArXivIngestionPipeline:
    """Test ArXiv ingestion pipeline."""

    @pytest.fixture
    def mock_document_store(self):
        store = MagicMock()
        store.write_documents = MagicMock()
        return store

    @pytest.fixture
    def pipeline(self, mock_document_store, mock_chunker, mock_embedder):
        return ArXivIngestionPipeline(mock_document_store, mock_chunker, mock_embedder)

    @pytest.mark.asyncio
    async def test_fetch_paper_success(self, pipeline):
        arxiv_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
            <entry>
                <id>http://arxiv.org/abs/2401.12345v1</id>
                <title>Test Paper Title</title>
                <summary>This is a test abstract about transformers.</summary>
                <author><name>Author One</name></author>
                <author><name>Author Two</name></author>
                <category term="cs.CL"/>
                <category term="cs.AI"/>
                <published>2024-01-20T00:00:00Z</published>
                <updated>2024-01-21T00:00:00Z</updated>
            </entry>
        </feed>"""

        with patch.object(pipeline, 'session') as mock_session:
            mock_response = AsyncMock()
            mock_response.status = 200
            mock_response.text = AsyncMock(return_value=arxiv_xml)
            mock_session.get.return_value.__aenter__.return_value = mock_response

            result = await pipeline.fetch_paper("2401.12345")

            assert result is not None
            assert result["arxiv_id"] == "2401.12345v1"
            assert result["title"] == "Test Paper Title"
            assert "transformers" in result["abstract"]
            assert result["authors"] == ["Author One", "Author Two"]
            assert "cs.CL" in result["categories"]

    @pytest.mark.asyncio
    async def test_fetch_paper_not_found(self, pipeline):
        with patch.object(pipeline, 'session') as mock_session:
            mock_response = AsyncMock()
            mock_response.status = 404
            mock_session.get.return_value.__aenter__.return_value = mock_response

            result = await pipeline.fetch_paper("nonexistent")
            assert result is None

    @pytest.mark.asyncio
    async def test_run_success(self, pipeline):
        # Mock the entire pipeline
        from datetime import datetime

        with patch.object(pipeline, 'fetch_paper') as mock_fetch, \
             patch.object(pipeline, 'download_pdf') as mock_download, \
             patch.object(pipeline, 'extract_pdf_content') as mock_extract, \
             patch.object(pipeline, '_store_chunks') as mock_store_chunks, \
             patch.object(pipeline, '_store_paper_metadata') as mock_store_meta:

            mock_fetch.return_value = {
                "arxiv_id": "2401.12345",
                "title": "Test Paper",
                "abstract": "Test abstract",
                "authors": ["Author One"],
                "categories": ["cs.CL"],
                "published_date": datetime(2024, 1, 20, 0, 0, 0),
                "updated_date": "2024-01-21T00:00:00",
                "pdf_url": "https://arxiv.org/pdf/2401.12345.pdf",
                "source": "arxiv",
            }
            mock_download.return_value = b"fake pdf content"
            mock_extract.return_value = {
                "text": "Full paper text content",
                "tables": [{"page": 1, "data": [["A", "B"], ["1", "2"]]}],
                "figures": [{"page": 2, "xref": 1}],
                "page_count": 5,
            }
            mock_store_chunks.return_value = 10
            mock_store_meta.return_value = MagicMock(id="paper123")

            result = await pipeline.run("2401.12345")

            assert result.status == "success"
            # paper_id is generated by pipeline, not from mock
            assert result.paper_id is not None
            assert len(result.paper_id) > 0
            # chunks_created comes from embedded documents (mock chunker returns 5 docs)
            assert result.chunks_created == 5
            assert result.tables_extracted == 1
            assert result.figures_extracted == 1


class TestPubMedIngestionPipeline:
    """Test PubMed ingestion pipeline."""

    @pytest.fixture
    def mock_document_store(self):
        store = MagicMock()
        store.write_documents = MagicMock()
        return store

    @pytest.fixture
    def pipeline(self, mock_document_store, mock_chunker, mock_embedder):
        return PubMedIngestionPipeline(mock_document_store, mock_chunker, mock_embedder)

    @pytest.mark.asyncio
    async def test_fetch_paper_success(self, pipeline):
        summary_json = {
            "result": {
                "12345678": {
                    "uid": "12345678",
                    "title": "PubMed Test Paper",
                    "authors": [{"name": "Author One"}, {"name": "Author Two"}],
                    "fulljournalname": "Nature",
                    "pubdate": "2024 Jan",
                    "elocationid": "doi: 10.1038/test",
                }
            }
        }

        abstract_xml = """<PubmedArticle>
            <Abstract>
                <AbstractText>This is a test abstract from PubMed.</AbstractText>
            </Abstract>
        </PubmedArticle>"""

        with patch.object(pipeline, 'session') as mock_session:
            # Mock summary response
            mock_summary_resp = AsyncMock()
            mock_summary_resp.status = 200
            mock_summary_resp.json = AsyncMock(return_value=summary_json)

            # Mock abstract response
            mock_abstract_resp = AsyncMock()
            mock_abstract_resp.status = 200
            mock_abstract_resp.text = AsyncMock(return_value=abstract_xml)

            mock_session.get.side_effect = [
                MagicMock(__aenter__=AsyncMock(return_value=mock_summary_resp)),
                MagicMock(__aenter__=AsyncMock(return_value=mock_abstract_resp)),
            ]

            result = await pipeline.fetch_paper("12345678")

            assert result is not None
            assert result["pmid"] == "12345678"
            assert result["title"] == "PubMed Test Paper"
            assert "PubMed" in result["abstract"]
            assert result["journal"] == "Nature"


class TestLocalPDFIngestionPipeline:
    """Test Local PDF ingestion pipeline."""

    @pytest.fixture
    def mock_document_store(self):
        store = MagicMock()
        store.write_documents = MagicMock()
        return store

    @pytest.fixture
    def pipeline(self, mock_document_store, mock_chunker, mock_embedder):
        return LocalPDFIngestionPipeline(mock_document_store, mock_chunker, mock_embedder)

    @pytest.mark.asyncio
    async def test_run_file_not_found(self, pipeline):
        result = await pipeline.run("/nonexistent/path.pdf")

        assert result.status == "failed"
        assert "not found" in result.error.lower()

    @pytest.mark.asyncio
    async def test_run_success(self, pipeline):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(b"%PDF-1.4 fake pdf content")
            temp_path = f.name

        try:
            with patch.object(pipeline, 'extract_pdf_content') as mock_extract, \
                 patch.object(pipeline, '_store_chunks') as mock_store_chunks, \
                 patch.object(pipeline, '_store_paper_metadata') as mock_store_meta:

                mock_extract.return_value = {
                    "text": "Extracted text from PDF",
                    "tables": [],
                    "figures": [],
                    "page_count": 3,
                }
                mock_store_chunks.return_value = 5
                mock_store_meta.return_value = MagicMock(id="local123")

                result = await pipeline.run(temp_path)

                assert result.status == "success"
                assert result.chunks_created == 5
        finally:
            os.unlink(temp_path)


class TestIngestionPipelineFactory:
    """Test IngestionPipelineFactory."""

    @pytest.fixture
    def mock_document_store(self):
        return MagicMock()

    @pytest.fixture
    def mock_chunker(self):
        chunker = MagicMock(spec=AcademicDocumentSplitter)
        chunker.run = MagicMock(return_value={"documents": []})
        return chunker

    @pytest.fixture
    def mock_embedder(self):
        embedder = MagicMock(spec=MultiModalDocumentEmbedder)
        embedder.run = MagicMock(return_value={"documents": []})
        return embedder

    def test_create_arxiv(self, mock_document_store, mock_chunker, mock_embedder):
        pipeline = IngestionPipelineFactory.create("arxiv", mock_document_store, chunker=mock_chunker, embedder=mock_embedder)
        assert isinstance(pipeline, ArXivIngestionPipeline)

    def test_create_pubmed(self, mock_document_store, mock_chunker, mock_embedder):
        pipeline = IngestionPipelineFactory.create("pubmed", mock_document_store, chunker=mock_chunker, embedder=mock_embedder)
        assert isinstance(pipeline, PubMedIngestionPipeline)

    def test_create_patent(self, mock_document_store, mock_chunker, mock_embedder):
        pipeline = IngestionPipelineFactory.create("patent", mock_document_store, chunker=mock_chunker, embedder=mock_embedder)
        assert isinstance(pipeline, PatentIngestionPipeline)

    def test_create_web(self, mock_document_store, mock_chunker, mock_embedder):
        pipeline = IngestionPipelineFactory.create("web", mock_document_store, chunker=mock_chunker, embedder=mock_embedder)
        assert isinstance(pipeline, WebIngestionPipeline)

    def test_create_local(self, mock_document_store, mock_chunker, mock_embedder):
        pipeline = IngestionPipelineFactory.create("local", mock_document_store, chunker=mock_chunker, embedder=mock_embedder)
        assert isinstance(pipeline, LocalPDFIngestionPipeline)

    def test_create_unknown(self, mock_document_store, mock_chunker, mock_embedder):
        with pytest.raises(ValueError):
            IngestionPipelineFactory.create("unknown", mock_document_store, chunker=mock_chunker, embedder=mock_embedder)

    def test_register_custom(self, mock_document_store, mock_chunker, mock_embedder):
        class CustomPipeline:
            def __init__(self, document_store, chunker=None, embedder=None):
                self.document_store = document_store
                self.chunker = chunker
                self.embedder = embedder

        IngestionPipelineFactory.register("custom", CustomPipeline)
        pipeline = IngestionPipelineFactory.create("custom", mock_document_store, chunker=mock_chunker, embedder=mock_embedder)
        assert isinstance(pipeline, CustomPipeline)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])