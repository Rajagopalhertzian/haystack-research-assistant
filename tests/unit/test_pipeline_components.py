"""
Unit tests for Pipeline Components.
"""

import pytest
from unittest.mock import MagicMock, patch

from haystack import Document
from haystack_research.pipelines.components.chunkers import (
    AcademicSectionSplitter,
    AcademicDocumentSplitter,
    TableAwareChunker,
    FigureAwareChunker,
)
from haystack_research.pipelines.components.embedders import (
    BGEM3Embedder,
    TableBERTEmbedder,
    CLIPEmbedder,
    MultiModalDocumentEmbedder,
    MultiModalTextEmbedder,
)
from haystack_research.pipelines.components.retrievers import (
    ReciprocalRankFusion,
    CrossEncoderReranker,
    RetrievalResult,
    FusedResult,
)


class TestAcademicSectionSplitter:
    """Test AcademicSectionSplitter."""

    @pytest.fixture
    def splitter(self):
        return AcademicSectionSplitter()

    def test_identify_sections(self, splitter):
        text = """Abstract
This is the abstract.

Introduction
This is the introduction.

Methods
This is the methods section.

Results
These are the results.

Discussion
This is the discussion.

Conclusion
This is the conclusion."""

        sections = splitter.identify_sections(text)

        assert len(sections) >= 6
        section_types = [s["type"] for s in sections]
        assert "abstract" in section_types
        assert "introduction" in section_types
        assert "methods" in section_types
        assert "results" in section_types
        assert "discussion" in section_types
        assert "conclusion" in section_types

    def test_extract_citations(self, splitter):
        text = "This is a claim [1]. Another claim (Smith, 2024). And [Smith2024]."
        citations = splitter.extract_citations(text)

        assert "[1]" in citations
        assert "(Smith, 2024)" in citations
        assert "[Smith2024]" in citations

    def test_has_table(self, splitter):
        assert splitter.has_table("See Table 1 for details") is True
        assert splitter.has_table("Tab. 2 shows results") is True
        assert splitter.has_table("No table here") is False

    def test_has_figure(self, splitter):
        assert splitter.has_figure("Figure 1 shows the diagram") is True
        assert splitter.has_figure("Fig. 2 illustrates") is True
        assert splitter.has_figure("No figure") is False

    def test_has_formula(self, splitter):
        assert splitter.has_formula("The formula is $E=mc^2$") is True
        assert splitter.has_formula("Using \\[x^2\\] notation") is True
        assert splitter.has_formula("No formula") is False


class TestAcademicDocumentSplitter:
    """Test AcademicDocumentSplitter."""

    @pytest.fixture
    def splitter(self):
        return AcademicDocumentSplitter(chunk_size=200, chunk_overlap=20)

    def test_split_with_sections(self, splitter):
        doc = Document(
            content="""Abstract
This is a short abstract.

Introduction
This is the introduction with some content that should be split into chunks because it is quite long and contains multiple sentences that need to be processed properly.

Methods
We used a novel approach.""",
            meta={"source": "test"},
            id="test_doc",
        )

        result = splitter.run(documents=[doc])
        chunks = result["documents"]

        assert len(chunks) > 0
        for chunk in chunks:
            assert "section_type" in chunk.meta
            assert chunk.meta["section_type"] in [
                "abstract", "introduction", "methods", "results",
                "discussion", "conclusion", "references", "appendix",
                "numbered_section", "uppercase_section", "other"
            ]

    def test_chunk_metadata(self, splitter):
        doc = Document(
            content="Introduction\nThis has a citation [1].\nAnd a Table 1 reference.",
            meta={},
            id="test",
        )

        result = splitter.run(documents=[doc])
        chunks = result["documents"]

        for chunk in chunks:
            assert "citations" in chunk.meta
            assert "contains_table" in chunk.meta
            assert "contains_figure" in chunk.meta
            assert "contains_formula" in chunk.meta


class TestTableAwareChunker:
    """Test TableAwareChunker."""

    @pytest.fixture
    def chunker(self):
        return TableAwareChunker(context_sentences=2)

    def test_extract_tables(self, chunker):
        doc = Document(
            content="""Some text before.

Table 1: Results
Col1 | Col2
A    | B

Text after table.""",
            meta={"source": "test"},
            id="test_doc",
        )

        result = chunker.run(documents=[doc])
        docs = result["documents"]

        # Should have original doc + table docs
        assert len(docs) >= 2
        table_docs = [d for d in docs if d.meta.get("content_type") == "table"]
        assert len(table_docs) == 1
        assert "Table 1" in table_docs[0].content


class TestFigureAwareChunker:
    """Test FigureAwareChunker."""

    @pytest.fixture
    def chunker(self):
        return FigureAwareChunker(context_sentences=2)

    def test_extract_figures(self, chunker):
        doc = Document(
            content="""Some text before.

Figure 1: Diagram
This is a caption.

Text after figure.""",
            meta={"source": "test"},
            id="test_doc",
        )

        result = chunker.run(documents=[doc])
        docs = result["documents"]

        assert len(docs) >= 2
        figure_docs = [d for d in docs if d.meta.get("content_type") == "figure"]
        assert len(figure_docs) == 1
        assert "Figure 1" in figure_docs[0].content


class TestBGEM3Embedder:
    """Test BGEM3Embedder."""

    @pytest.fixture
    def embedder(self):
        with patch("sentence_transformers.SentenceTransformer") as mock_st:
            mock_model = MagicMock()
            mock_model.encode.return_value = [[0.1] * 1024, [0.2] * 1024]
            mock_model.device.type = "cpu"
            mock_st.return_value = mock_model

            yield BGEM3Embedder()

    def test_embed_text(self, embedder):
        texts = ["Hello world", "Test text"]
        embeddings = embedder.embed_text(texts)

        assert embeddings.shape == (2, 1024)

    def test_get_dimension(self, embedder):
        assert embedder.get_dimension() == 1024

    def test_get_model_name(self, embedder):
        assert embedder.get_model_name() == "BAAI/bge-m3"


class TestTableBERTEmbedder:
    """Test TableBERTEmbedder."""

    @pytest.fixture
    def embedder(self):
        with patch("sentence_transformers.SentenceTransformer") as mock_st:
            mock_model = MagicMock()
            mock_model.encode.return_value = [[0.1] * 768]
            mock_st.return_value = mock_model

            yield TableBERTEmbedder()

    def test_embed_table(self, embedder):
        table_data = [
            ["Header1", "Header2"],
            ["Value1", "Value2"],
        ]
        headers = ["Header1", "Header2"]

        embedding = embedder.embed_table(table_data, headers)

        assert embedding.shape == (768,)

    def test_get_dimension(self, embedder):
        assert embedder.get_dimension() == 768


class TestCLIPEmbedder:
    """Test CLIPEmbedder."""

    @pytest.fixture
    def embedder(self):
        with patch("sentence_transformers.SentenceTransformer") as mock_st:
            mock_model = MagicMock()
            mock_model.encode.return_value = [[0.1] * 512]
            mock_st.return_value = mock_model

            yield CLIPEmbedder()

    def test_embed_text(self, embedder):
        texts = ["A figure caption"]
        embeddings = embedder.embed_text(texts)

        assert embeddings.shape == (1, 512)

    def test_get_dimension(self, embedder):
        assert embedder.get_dimension() == 512


class TestReciprocalRankFusion:
    """Test ReciprocalRankFusion."""

    def test_fuse_basic(self):
        rrf = ReciprocalRankFusion(k=60)

        # Create mock results
        doc1 = Document(id="doc1", content="Content 1")
        doc2 = Document(id="doc2", content="Content 2")
        doc3 = Document(id="doc3", content="Content 3")

        results = [
            RetrievalResult(
                documents=[doc1, doc2, doc3],
                scores=[0.9, 0.8, 0.7],
                retriever_name="retriever1",
            ),
            RetrievalResult(
                documents=[doc2, doc1, doc3],
                scores=[0.85, 0.75, 0.65],
                retriever_name="retriever2",
            ),
        ]

        fused = rrf.fuse(results, top_k=3)

        assert len(fused) == 3
        assert all(isinstance(f, FusedResult) for f in fused)
        # doc1 and doc2 appear in both, should rank higher
        assert fused[0].document.id in ["doc1", "doc2"]

    def test_fuse_single_retriever(self):
        rrf = ReciprocalRankFusion(k=60)

        doc1 = Document(id="doc1", content="Content 1")
        doc2 = Document(id="doc2", content="Content 2")

        results = [
            RetrievalResult(
                documents=[doc1, doc2],
                scores=[0.9, 0.8],
                retriever_name="retriever1",
            ),
        ]

        fused = rrf.fuse(results, top_k=2)

        assert len(fused) == 2
        assert fused[0].document.id == "doc1"
        assert fused[1].document.id == "doc2"


class TestCrossEncoderReranker:
    """Test CrossEncoderReranker."""

    @pytest.fixture
    def reranker(self):
        with patch("sentence_transformers.CrossEncoder") as mock_ce:
            mock_model = MagicMock()
            mock_model.predict.return_value = [0.9, 0.7, 0.5]
            mock_ce.return_value = mock_model

            yield CrossEncoderReranker()

    def test_rerank(self, reranker):
        docs = [
            Document(id="doc1", content="Content 1"),
            Document(id="doc2", content="Content 2"),
            Document(id="doc3", content="Content 3"),
        ]

        results = reranker.rerank("query", docs, top_k=2)

        assert len(results) == 2
        assert results[0][0].id == "doc1"  # Highest score
        assert results[1][0].id == "doc2"

    def test_rerank_empty(self, reranker):
        results = reranker.rerank("query", [])
        assert results == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])