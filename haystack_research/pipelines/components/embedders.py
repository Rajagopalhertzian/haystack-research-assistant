"""
Multi-modal Embedders for Academic Documents.

Provides embeddings for:
- Text: BGE-M3 (1024-dim) - state-of-the-art multilingual
- Tables: TableBERT (768-dim) - table structure aware
- Figures: CLIP (512-dim) - vision-language
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union

import numpy as np
from haystack import Document, component

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False


logger = logging.getLogger(__name__)


class BaseMultiModalEmbedder(ABC):
    """Base class for multi-modal embedders."""

    @abstractmethod
    def embed_text(self, texts: List[str]) -> np.ndarray:
        """Embed text inputs."""
        pass

    @abstractmethod
    def get_dimension(self) -> int:
        """Get embedding dimension."""
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """Get model name."""
        pass


class BGEM3Embedder(BaseMultiModalEmbedder):
    """
    BGE-M3 Embedder - State-of-the-art multilingual embeddings.

    Features:
    - 1024 dimensions
    - Supports 100+ languages
    - Dense + sparse + multi-vector retrieval
    - Excellent for academic text
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: Optional[str] = None,
        normalize: bool = True,
        use_fp16: bool = True,
    ):
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers not installed")

        self.model_name = model_name
        self.normalize = normalize

        self.model = SentenceTransformer(model_name, device=device)
        if use_fp16 and self.model.device.type == "cuda":
            self.model.half()

        # Enable multi-vector retrieval if supported
        self._supports_sparse = True

    def embed_text(self, texts: List[str]) -> np.ndarray:
        """Generate dense embeddings."""
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings

    def embed_sparse(self, texts: List[str]) -> List[Dict[int, float]]:
        """Generate sparse embeddings (lexical weights)."""
        # BGE-M3 supports sparse embeddings via its tokenizer
        # This is a simplified version - full implementation uses the model's sparse head
        sparse_embeddings = []
        for text in texts:
            # Use tokenizer to get token weights
            tokens = self.model.tokenize([text])
            # Simplified: uniform weights for now
            # Real implementation would use the model's sparse output
            sparse_embeddings.append({i: 1.0 for i in range(len(tokens["input_ids"][0]))})
        return sparse_embeddings

    def embed_colbert(self, texts: List[str]) -> List[np.ndarray]:
        """Generate ColBERT-style multi-vector embeddings."""
        # BGE-M3 can output token-level embeddings
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
            output_value="token_embeddings",  # Returns list of arrays per token
        )
        return embeddings

    def get_dimension(self) -> int:
        return 1024

    def get_model_name(self) -> str:
        return self.model_name


class TableBERTEmbedder(BaseMultiModalEmbedder):
    """
    TableBERT Embedder - Table structure aware embeddings.

    Features:
    - 768 dimensions
    - Understands table structure (rows, columns, headers)
    - Handles numerical data in tables

    Note: The default model (microsoft/tablebert-base) is gated on HuggingFace.
    If unavailable, falls back to BGE-M3 for table embeddings.
    """

    def __init__(
        self,
        model_name: str = "microsoft/tablebert-base",
        device: Optional[str] = None,
        max_length: int = 512,
        fallback_embedder: Optional[Any] = None,
    ):
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers not installed")

        self.model_name = model_name
        self.max_length = max_length
        self._model = None
        self._fallback_embedder = fallback_embedder
        self._load_model(device)

    def _load_model(self, device: Optional[str]) -> None:
        """Load model, with fallback on failure."""
        try:
            self._model = SentenceTransformer(self.model_name, device=device)
            logger.info(f"Loaded TableBERT model: {self.model_name}")
        except Exception as e:
            logger.warning(f"Failed to load TableBERT model '{self.model_name}': {e}. Using fallback.")
            self._model = None

    def embed_text(self, texts: List[str]) -> np.ndarray:
        """Generate table embeddings."""
        if self._model is not None:
            embeddings = self._model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return embeddings
        elif self._fallback_embedder is not None:
            return self._fallback_embedder.embed_text(texts)
        else:
            # Ultimate fallback: return zeros with correct dimension
            return np.zeros((len(texts), 768), dtype=np.float32)

    def embed_table(self, table_data: List[List[str]], headers: Optional[List[str]] = None) -> np.ndarray:
        """
        Embed structured table data.

        Args:
            table_data: List of rows, each row is list of cell values
            headers: Optional column headers
        """
        # Linearize table with structure markers
        linearized = self._linearize_table(table_data, headers)
        return self.embed_text([linearized])[0]

    def _linearize_table(self, table_data: List[List[str]], headers: Optional[List[str]]) -> str:
        """Convert table to structured text representation."""
        parts = []

        if headers:
            parts.append("Headers: " + " | ".join(headers))

        for i, row in enumerate(table_data):
            parts.append(f"Row {i+1}: " + " | ".join(str(cell) for cell in row))

        return "\n".join(parts)

    def get_dimension(self) -> int:
        return 768

    def get_model_name(self) -> str:
        return self.model_name

    @property
    def is_fallback(self) -> bool:
        """Check if using fallback embedder."""
        return self._model is None


class CLIPEmbedder(BaseMultiModalEmbedder):
    """
    CLIP Embedder - Vision-language embeddings for figures.

    Features:
    - 512 dimensions (ViT-B/32) or 768 (ViT-L/14)
    - Joint image-text embedding space
    - Good for figure captions and visual content
    """

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: Optional[str] = None,
    ):
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers not installed")

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)

    def embed_text(self, texts: List[str]) -> np.ndarray:
        """Generate text embeddings (for captions)."""
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings

    def embed_image(self, images: List[Any]) -> np.ndarray:
        """
        Generate image embeddings.

        Args:
            images: List of PIL Images or image paths
        """
        embeddings = self.model.encode(
            images,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings

    def get_dimension(self) -> int:
        return 512  # ViT-B/32

    def get_model_name(self) -> str:
        return self.model_name


@component
class MultiModalDocumentEmbedder:
    """
    Haystack component for multi-modal document embedding.

    Routes documents to appropriate embedder based on content_type metadata:
    - text -> BGE-M3
    - table -> TableBERT (falls back to BGE-M3 if gated)
    - figure -> CLIP (text) or CLIP (image)
    """

    def __init__(
        self,
        text_model: str = "BAAI/bge-m3",
        table_model: str = "microsoft/tablebert-base",
        figure_model: str = "openai/clip-vit-base-patch32",
        device: Optional[str] = None,
        batch_size: int = 32,
    ):
        self.text_embedder = BGEM3Embedder(text_model, device=device)
        self.table_embedder = TableBERTEmbedder(
            table_model,
            device=device,
            fallback_embedder=self.text_embedder
        )
        self.figure_embedder = CLIPEmbedder(figure_model, device=device)
        self.batch_size = batch_size

    @component.output_types(documents=List[Document])
    def run(self, documents: List[Document]) -> Dict[str, List[Document]]:
        """Embed documents with appropriate model."""
        # Group by content type
        text_docs = []
        table_docs = []
        figure_docs = []
        other_docs = []

        for doc in documents:
            content_type = doc.meta.get("content_type", "text")
            if content_type == "table":
                table_docs.append(doc)
            elif content_type == "figure":
                figure_docs.append(doc)
            elif content_type == "text":
                text_docs.append(doc)
            else:
                other_docs.append(doc)

        # Embed each group
        output_docs = []

        for docs, embedder, embed_type in [
            (text_docs, self.text_embedder, "bge-m3"),
            (table_docs, self.table_embedder, "tablebert"),
            (figure_docs, self.figure_embedder, "clip"),
            (other_docs, self.text_embedder, "bge-m3"),  # Default to text
        ]:
            if not docs:
                continue

            texts = [d.content for d in docs]
            embeddings = embedder.embed_text(texts)

            for doc, embedding in zip(docs, embeddings):
                doc.embedding = embedding
                doc.meta["embedding_model"] = embed_type
                doc.meta["embedding_dimension"] = embedder.get_dimension()
                output_docs.append(doc)

        return {"documents": output_docs}


@component
class MultiModalTextEmbedder:
    """
    Haystack component for multi-modal query embedding.

    Generates embeddings for all modalities for a single query
    to enable multi-vector search.
    """

    def __init__(
        self,
        text_model: str = "BAAI/bge-m3",
        table_model: str = "microsoft/tablebert-base",
        figure_model: str = "openai/clip-vit-base-patch32",
        device: Optional[str] = None,
    ):
        self.text_embedder = BGEM3Embedder(text_model, device=device)
        self.table_embedder = TableBERTEmbedder(table_model, device=device)
        self.figure_embedder = CLIPEmbedder(figure_model, device=device)

    @component.output_types(
        text_embedding=List[float],
        table_embedding=List[float],
        figure_embedding=List[float],
        sparse_embedding=Dict[int, float],
        colbert_embeddings=List[List[float]],
    )
    def run(self, text: str) -> Dict[str, Any]:
        """Generate all embeddings for a query."""
        text_emb = self.text_embedder.embed_text([text])[0].tolist()
        table_emb = self.table_embedder.embed_text([text])[0].tolist()
        figure_emb = self.figure_embedder.embed_text([text])[0].tolist()

        # Get sparse and ColBERT from BGE-M3
        sparse_emb = self.text_embedder.embed_sparse([text])[0]
        colbert_embs = self.text_embedder.embed_colbert([text])[0].tolist()

        return {
            "text_embedding": text_emb,
            "table_embedding": table_emb,
            "figure_embedding": figure_emb,
            "sparse_embedding": sparse_emb,
            "colbert_embeddings": colbert_embs,
        }