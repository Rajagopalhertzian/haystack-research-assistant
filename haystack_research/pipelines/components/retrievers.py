"""
Multi-Vector Hybrid Retrievers with RRF Fusion and Cross-Encoder Reranking.

Implements:
- Multi-vector search (text, tables, figures)
- Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking (BGE-reranker-v2-m3)
- Citation graph traversal
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from haystack import Document, component
from haystack.document_stores.types import FilterPolicy
from abc import ABC, abstractmethod
from typing import List

# Haystack 3.x doesn't have BaseRetriever, create a local protocol
class BaseRetriever(ABC):
    """Abstract base class for retrievers (Haystack 3.x compatible)."""

    @abstractmethod
    def run(self, query: str, top_k: int = 10, **kwargs) -> List[Document]:
        pass

try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError:
    CROSS_ENCODER_AVAILABLE = False


@dataclass
class RetrievalResult:
    """Result from a single retriever."""
    documents: List[Document]
    scores: List[float]
    retriever_name: str


@dataclass
class FusedResult:
    """Result after RRF fusion."""
    document: Document
    fused_score: float
    individual_scores: Dict[str, float]
    ranks: Dict[str, int]


class ReciprocalRankFusion:
    """
    Reciprocal Rank Fusion for combining multiple retriever results.

    RRF formula: score = sum(1 / (k + rank_i)) for each retriever i
    where k is a constant (typically 60)
    """

    def __init__(self, k: int = 60):
        self.k = k

    def fuse(
        self,
        results: List[RetrievalResult],
        top_k: int = 20,
    ) -> List[FusedResult]:
        """
        Fuse results from multiple retrievers using RRF.

        Args:
            results: List of RetrievalResult from different retrievers
            top_k: Number of top results to return

        Returns:
            List of FusedResult sorted by fused score
        """
        # Track document scores and ranks per retriever
        doc_scores: Dict[str, Dict[str, float]] = {}  # doc_id -> {retriever: score}
        doc_ranks: Dict[str, Dict[str, int]] = {}     # doc_id -> {retriever: rank}
        doc_objects: Dict[str, Document] = {}

        for result in results:
            for rank, (doc, score) in enumerate(zip(result.documents, result.scores), 1):
                doc_id = doc.id

                if doc_id not in doc_scores:
                    doc_scores[doc_id] = {}
                    doc_ranks[doc_id] = {}
                    doc_objects[doc_id] = doc

                doc_scores[doc_id][result.retriever_name] = score
                doc_ranks[doc_id][result.retriever_name] = rank

        # Calculate RRF scores
        fused_results = []
        for doc_id, scores in doc_scores.items():
            rrf_score = 0.0
            individual_scores = {}

            for retriever_name, rank in doc_ranks[doc_id].items():
                rrf_score += 1.0 / (self.k + rank)
                individual_scores[retriever_name] = scores.get(retriever_name, 0.0)

            fused_results.append(FusedResult(
                document=doc_objects[doc_id],
                fused_score=rrf_score,
                individual_scores=individual_scores,
                ranks=doc_ranks[doc_id],
            ))

        # Sort by fused score descending
        fused_results.sort(key=lambda x: x.fused_score, reverse=True)

        return fused_results[:top_k]


class CrossEncoderReranker:
    """
    Cross-encoder reranker using BGE-reranker-v2-m3.

    Takes query-document pairs and outputs relevance scores.
    More accurate than bi-encoder but slower.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: Optional[str] = None,
        batch_size: int = 32,
        max_length: int = 512,
    ):
        if not CROSS_ENCODER_AVAILABLE:
            raise ImportError("sentence-transformers not installed")

        self.model = CrossEncoder(model_name, device=device, max_length=max_length)
        self.batch_size = batch_size
        self.model_name = model_name

    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: Optional[int] = None,
        return_scores: bool = True,
    ) -> List[Tuple[Document, float]]:
        """
        Rerank documents by relevance to query.

        Args:
            query: Search query
            documents: Documents to rerank
            top_k: Number of top results to return
            return_scores: Whether to return scores

        Returns:
            List of (document, score) tuples sorted by score
        """
        if not documents:
            return []

        # Prepare pairs
        pairs = [(query, doc.content) for doc in documents]

        # Get scores
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        # Combine and sort
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        if top_k:
            scored_docs = scored_docs[:top_k]

        if return_scores:
            return scored_docs
        return [doc for doc, _ in scored_docs]

    def rerank_with_metadata(
        self,
        query: str,
        documents: List[Document],
        top_k: Optional[int] = None,
    ) -> List[Document]:
        """Rerank and return documents with rerank_score in metadata."""
        scored = self.rerank(query, documents, top_k, return_scores=True)

        for doc, score in scored:
            doc.meta["rerank_score"] = float(score)
            doc.meta["reranker_model"] = self.model_name

        return [doc for doc, _ in scored]


@component
class MultiVectorRetriever:
    """
    Haystack component for multi-vector hybrid retrieval.

    Performs parallel search across:
    - Text vectors (BGE-M3 dense + sparse + ColBERT)
    - Table vectors (TableBERT)
    - Figure vectors (CLIP)

    Fuses results with RRF and optionally reranks with cross-encoder.
    """

    def __init__(
        self,
        document_store,
        text_embedder,
        table_embedder=None,
        figure_embedder=None,
        reranker: Optional[CrossEncoderReranker] = None,
        top_k: int = 20,
        rrf_k: int = 60,
        enable_rerank: bool = True,
        filters: Optional[Dict] = None,
    ):
        self.document_store = document_store
        self.text_embedder = text_embedder
        self.table_embedder = table_embedder
        self.figure_embedder = figure_embedder
        self.reranker = reranker
        self.top_k = top_k
        self.rrf = ReciprocalRankFusion(k=rrf_k)
        self.enable_rerank = enable_rerank
        self.filters = filters

    @component.output_types(documents=List[Document])
    def run(
        self,
        query: str,
        text_embedding: List[float],
        table_embedding: Optional[List[float]] = None,
        figure_embedding: Optional[List[float]] = None,
        sparse_embedding: Optional[Dict[int, float]] = None,
        colbert_embeddings: Optional[List[List[float]]] = None,
        top_k: Optional[int] = None,
        filters: Optional[Dict] = None,
        enable_rerank: Optional[bool] = None,
    ) -> Dict[str, List[Document]]:
        """Run multi-vector retrieval."""
        k = top_k or self.top_k
        rerank = enable_rerank if enable_rerank is not None else self.enable_rerank
        search_filters = filters or self.filters

        results = []

        # 1. Text vector search (dense)
        text_docs = self._search_dense(
            "embedding",
            text_embedding,
            k * 2,
            search_filters,
        )
        results.append(RetrievalResult(text_docs[0], text_docs[1], "text_dense"))

        # 2. Sparse search (lexical) - if available
        if sparse_embedding and hasattr(self.document_store, "_sparse_search"):
            sparse_docs = self._search_sparse(sparse_embedding, k * 2, search_filters)
            results.append(RetrievalResult(sparse_docs[0], sparse_docs[1], "text_sparse"))

        # 3. Table vector search
        if table_embedding and self.table_embedder:
            table_docs = self._search_dense(
                "table_embedding",
                table_embedding,
                k,
                search_filters,
            )
            results.append(RetrievalResult(table_docs[0], table_docs[1], "table"))

        # 4. Figure vector search
        if figure_embedding and self.figure_embedder:
            figure_docs = self._search_dense(
                "figure_embedding",
                figure_embedding,
                k,
                search_filters,
            )
            results.append(RetrievalResult(figure_docs[0], figure_docs[1], "figure"))

        # Fuse with RRF
        fused = self.rrf.fuse(results, top_k=k * 2)
        fused_docs = [r.document for r in fused]

        # Rerank with cross-encoder
        if rerank and self.reranker and fused_docs:
            fused_docs = self.reranker.rerank_with_metadata(query, fused_docs, top_k=k)

        return {"documents": fused_docs[:k]}

    def _search_dense(
        self,
        embedding_field: str,
        query_embedding: List[float],
        top_k: int,
        filters: Optional[Dict],
    ) -> Tuple[List[Document], List[float]]:
        """Search by dense vector."""
        # This would use the document store's vector search
        # Implementation depends on the specific document store (Qdrant, pgvector, etc.)
        docs = self.document_store.embedding_retrieval(
            query_embedding=query_embedding,
            top_k=top_k,
            filters=filters,
            embedding_field=embedding_field,
        )
        scores = [d.score for d in docs] if docs else []
        return docs, scores

    def _search_sparse(
        self,
        sparse_embedding: Dict[int, float],
        top_k: int,
        filters: Optional[Dict],
    ) -> Tuple[List[Document], List[float]]:
        """Search by sparse vector (BM25-like)."""
        docs = self.document_store.sparse_embedding_retrieval(
            query_sparse_embedding=sparse_embedding,
            top_k=top_k,
            filters=filters,
        )
        scores = [d.score for d in docs] if docs else []
        return docs, scores


@component
class CitationGraphRetriever:
    """
    Retriever that traverses citation graph.

    Given a paper, finds:
    - Papers it cites (references)
    - Papers that cite it (citations)
    - Co-cited papers (bibliographic coupling)
    """

    def __init__(
        self,
        document_store,
        max_depth: int = 2,
        max_results: int = 10,
    ):
        self.document_store = document_store
        self.max_depth = max_depth
        self.max_results = max_results

    @component.output_types(documents=List[Document])
    def run(
        self,
        paper_id: str,
        direction: str = "both",  # "forward", "backward", "both"
        depth: Optional[int] = None,
    ) -> Dict[str, List[Document]]:
        """Traverse citation graph from a paper."""
        d = depth or self.max_depth
        all_docs = []
        visited = set()

        # Get seed paper
        seed = self.document_store.get_document_by_id(paper_id)
        if not seed:
            return {"documents": []}

        all_docs.append(seed)
        visited.add(paper_id)

        # Traverse
        current_level = [seed]
        for level in range(d):
            next_level = []
            for doc in current_level:
                # Get citations (papers this paper cites)
                if direction in ("backward", "both"):
                    cited = self._get_cited_papers(doc)
                    for c in cited:
                        if c.id not in visited:
                            visited.add(c.id)
                            c.meta["citation_direction"] = "backward"
                            c.meta["citation_depth"] = level + 1
                            next_level.append(c)
                            all_docs.append(c)

                # Get citing papers (papers that cite this paper)
                if direction in ("forward", "both"):
                    citing = self._get_citing_papers(doc)
                    for c in citing:
                        if c.id not in visited:
                            visited.add(c.id)
                            c.meta["citation_direction"] = "forward"
                            c.meta["citation_depth"] = level + 1
                            next_level.append(c)
                            all_docs.append(c)

            current_level = next_level
            if not current_level:
                break

        # Limit results
        return {"documents": all_docs[:self.max_results]}

    def _get_cited_papers(self, doc: Document) -> List[Document]:
        """Get papers cited by this document."""
        # Extract DOIs/references from document metadata
        references = doc.meta.get("references", [])
        cited = []
        for ref in references:
            # Look up by DOI or title
            results = self.document_store.filter_documents(
                filters={"field": "doi", "operator": "==", "value": ref.get("doi")}
            ) if ref.get("doi") else []
            if not results and ref.get("title"):
                results = self.document_store.filter_documents(
                    filters={"field": "title", "operator": "==", "value": ref.get("title")}
                )
            cited.extend(results)
        return cited

    def _get_citing_papers(self, doc: Document) -> List[Document]:
        """Get papers that cite this document."""
        # Look for papers that have this paper in their references
        doi = doc.meta.get("doi")
        title = doc.meta.get("title")

        if not doi and not title:
            return []

        filters = []
        if doi:
            filters.append({"field": "references.doi", "operator": "==", "value": doi})
        if title:
            filters.append({"field": "references.title", "operator": "==", "value": title})

        if len(filters) == 1:
            return self.document_store.filter_documents(filters=filters[0])
        else:
            return self.document_store.filter_documents(
                filters={"operator": "OR", "conditions": filters}
            )


@component
class HybridRetriever:
    """
    High-level hybrid retriever combining:
    - Multi-vector search
    - Citation graph traversal
    - Keyword/BM25 search
    """

    def __init__(
        self,
        document_store,
        multi_vector_retriever: MultiVectorRetriever,
        citation_retriever: CitationGraphRetriever,
        bm25_retriever=None,
        default_top_k: int = 20,
    ):
        self.document_store = document_store
        self.multi_vector = multi_vector_retriever
        self.citation = citation_retriever
        self.bm25 = bm25_retriever
        self.default_top_k = default_top_k

    @component.output_types(documents=List[Document])
    def run(
        self,
        query: str,
        query_embeddings: Dict[str, Any],
        paper_id: Optional[str] = None,
        top_k: Optional[int] = None,
        include_citations: bool = True,
        filters: Optional[Dict] = None,
    ) -> Dict[str, List[Document]]:
        """Run hybrid retrieval."""
        k = top_k or self.default_top_k
        all_docs = []

        # 1. Multi-vector search
        mv_results = self.multi_vector.run(
            query=query,
            text_embedding=query_embeddings.get("text_embedding"),
            table_embedding=query_embeddings.get("table_embedding"),
            figure_embedding=query_embedding.get("figure_embedding"),
            sparse_embedding=query_embeddings.get("sparse_embedding"),
            colbert_embeddings=query_embeddings.get("colbert_embeddings"),
            top_k=k,
            filters=filters,
        )
        all_docs.extend(mv_results["documents"])

        # 2. BM25 search (if available)
        if self.bm25:
            bm25_results = self.bm25.run(query=query, top_k=k, filters=filters)
            all_docs.extend(bm25_results.get("documents", []))

        # 3. Citation graph (if paper_id provided)
        if include_citations and paper_id:
            citation_results = self.citation.run(paper_id=paper_id, depth=1)
            all_docs.extend(citation_results["documents"])

        # Deduplicate by ID
        seen = set()
        unique_docs = []
        for doc in all_docs:
            if doc.id not in seen:
                seen.add(doc.id)
                unique_docs.append(doc)

        return {"documents": unique_docs[:k * 2]}