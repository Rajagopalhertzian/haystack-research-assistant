"""
Document Ingestion Pipelines.

Pipelines for:
- ArXiv papers
- PubMed papers
- Patent documents
- Web pages
- Local PDFs
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, AsyncIterator, Dict, List, Optional

import aiohttp
import fitz  # PyMuPDF
from haystack import Document, Pipeline
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentCleaner
from haystack.components.writers import DocumentWriter

from haystack_research.pipelines.components.chunkers import AcademicDocumentSplitter
from haystack_research.pipelines.components.embedders import MultiModalDocumentEmbedder
from haystack_research.storage.database import get_async_session
from haystack_research.storage.models.paper import Paper, PaperChunk, PaperTable, PaperFigure
from haystack_research.storage.repositories.paper import PaperRepository

logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    """Result of document ingestion."""
    paper_id: str
    title: str
    chunks_created: int
    tables_extracted: int
    figures_extracted: int
    status: str
    error: Optional[str] = None


class BaseIngestionPipeline:
    """Base class for ingestion pipelines."""

    def __init__(
        self,
        document_store,
        chunker: Optional[AcademicDocumentSplitter] = None,
        embedder: Optional[MultiModalDocumentEmbedder] = None,
    ):
        self.document_store = document_store
        self.chunker = chunker or AcademicDocumentSplitter()
        self.embedder = embedder or MultiModalDocumentEmbedder()
        self.session = None

    async def initialize(self):
        """Initialize HTTP session."""
        self.session = aiohttp.ClientSession()

    async def close(self):
        """Close HTTP session."""
        if self.session:
            await self.session.close()

    def _generate_paper_id(self, source: str, identifier: str) -> str:
        """Generate unique paper ID."""
        return hashlib.sha256(f"{source}:{identifier}".encode()).hexdigest()[:16]

    async def _store_paper_metadata(
        self,
        paper_data: Dict[str, Any],
    ) -> Paper:
        """Store paper metadata in database."""
        async with get_async_session() as session:
            repo = PaperRepository(session)
            paper = await repo.create(paper_data)
            return paper

    async def _store_chunks(self, paper_id: str, chunks: List[Document]) -> int:
        """Store document chunks."""
        # Implementation depends on document store
        # For now, use document store's write
        self.document_store.write_documents(chunks)
        return len(chunks)

    async def run(self, *args, **kwargs) -> IngestionResult:
        """Run ingestion pipeline. Override in subclasses."""
        raise NotImplementedError


class ArXivIngestionPipeline(BaseIngestionPipeline):
    """
    ArXiv paper ingestion pipeline.

    Features:
    - Fetches from ArXiv API
    - Downloads PDF
    - Extracts metadata (title, authors, abstract, categories)
    - Processes with academic chunker
    - Stores in vector DB and PostgreSQL
    """

    ARXIV_API_URL = "http://export.arxiv.org/api/query"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pdf_converter = PyPDFToDocument()
        self.cleaner = DocumentCleaner()

    async def fetch_paper(self, arxiv_id: str) -> Optional[Dict[str, Any]]:
        """Fetch paper metadata from ArXiv API."""
        params = {
            "id_list": arxiv_id,
            "max_results": 1,
        }

        async with self.session.get(self.ARXIV_API_URL, params=params) as resp:
            if resp.status != 200:
                return None

            content = await resp.text()
            return self._parse_arxiv_response(content)

    def _parse_arxiv_response(self, xml: str) -> Optional[Dict[str, Any]]:
        """Parse ArXiv API XML response."""
        # Simplified parsing - in production use feedparser or xml.etree
        import xml.etree.ElementTree as ET

        try:
            root = ET.fromstring(xml)
            ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

            entry = root.find("atom:entry", ns)
            if entry is None:
                return None

            # Extract metadata
            arxiv_id = entry.find("atom:id", ns).text.split("/")[-1]
            title = entry.find("atom:title", ns).text.strip()
            summary = entry.find("atom:summary", ns).text.strip()

            authors = []
            for author in entry.findall("atom:author", ns):
                name = author.find("atom:name", ns).text
                authors.append(name)

            categories = []
            for cat in entry.findall("atom:category", ns):
                categories.append(cat.get("term"))

            published = entry.find("atom:published", ns).text
            updated = entry.find("atom:updated", ns).text

            # PDF link
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

            return {
                "arxiv_id": arxiv_id,
                "title": title,
                "abstract": summary,
                "authors": authors,
                "categories": categories,
                "published_date": datetime.fromisoformat(published.replace("Z", "+00:00")),
                "updated_date": datetime.fromisoformat(updated.replace("Z", "+00:00")),
                "pdf_url": pdf_url,
                "source": "arxiv",
            }
        except Exception as e:
            logger.error(f"Failed to parse ArXiv response: {e}")
            return None

    async def download_pdf(self, url: str) -> Optional[bytes]:
        """Download PDF from URL."""
        async with self.session.get(url) as resp:
            if resp.status == 200:
                return await resp.read()
        return None

    async def extract_pdf_content(self, pdf_bytes: bytes) -> Dict[str, Any]:
        """Extract text, tables, figures from PDF."""
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")

        full_text = []
        tables = []
        figures = []

        for page_num, page in enumerate(doc):
            # Extract text
            text = page.get_text()
            full_text.append(f"[Page {page_num + 1}]\n{text}")

            # Extract tables (simplified - use table detection)
            tabs = page.find_tables()
            for table in tabs:
                tables.append({
                    "page": page_num + 1,
                    "bbox": table.bbox,
                    "data": table.extract(),
                })

            # Extract images
            images = page.get_images(full=True)
            for img in images:
                figures.append({
                    "page": page_num + 1,
                    "xref": img[0],
                    "bbox": img[1:5] if len(img) > 4 else None,
                })

        doc.close()

        return {
            "text": "\n\n".join(full_text),
            "tables": tables,
            "figures": figures,
            "page_count": len(doc),
        }

    async def run(self, arxiv_id: str) -> IngestionResult:
        """Ingest a single ArXiv paper."""
        # Fetch metadata
        metadata = await self.fetch_paper(arxiv_id)
        if not metadata:
            return IngestionResult(
                paper_id="",
                title="",
                chunks_created=0,
                tables_extracted=0,
                figures_extracted=0,
                status="failed",
                error=f"Paper {arxiv_id} not found",
            )

        paper_id = self._generate_paper_id("arxiv", arxiv_id)

        # Download PDF
        pdf_bytes = await self.download_pdf(metadata["pdf_url"])
        if not pdf_bytes:
            return IngestionResult(
                paper_id=paper_id,
                title=metadata["title"],
                chunks_created=0,
                tables_extracted=0,
                figures_extracted=0,
                status="failed",
                error="Failed to download PDF",
            )

        # Extract content
        content = await self.extract_pdf_content(pdf_bytes)

        # Create documents
        documents = []

        # Main text document
        text_doc = Document(
            content=content["text"],
            meta={
                "paper_id": paper_id,
                "source": "arxiv",
                "arxiv_id": arxiv_id,
                "title": metadata["title"],
                "authors": metadata["authors"],
                "categories": metadata["categories"],
                "published_date": metadata["published_date"].isoformat(),
                "content_type": "text",
            },
            id=f"{paper_id}_text",
        )
        documents.append(text_doc)

        # Table documents
        for i, table in enumerate(content["tables"]):
            table_doc = Document(
                content=f"Table {i+1} (Page {table['page']}):\n{table['data']}",
                meta={
                    "paper_id": paper_id,
                    "source": "arxiv",
                    "content_type": "table",
                    "page_number": table["page"],
                    "table_index": i,
                },
                id=f"{paper_id}_table_{i}",
            )
            documents.append(table_doc)

        # Figure documents
        for i, figure in enumerate(content["figures"]):
            figure_doc = Document(
                content=f"Figure {i+1} (Page {figure['page']})",
                meta={
                    "paper_id": paper_id,
                    "source": "arxiv",
                    "content_type": "figure",
                    "page_number": figure["page"],
                    "figure_index": i,
                },
                id=f"{paper_id}_figure_{i}",
            )
            documents.append(figure_doc)

        # Chunk documents
        chunked = self.chunker.run(documents=documents)

        # Embed chunks
        embedded = self.embedder.run(documents=chunked["documents"])

        # Store in document store
        await self._store_chunks(paper_id, embedded["documents"])

        # Store metadata in PostgreSQL
        paper_data = {
            "id": paper_id,
            "source": "arxiv",
            "source_id": arxiv_id,
            "title": metadata["title"],
            "abstract": metadata["abstract"],
            "authors": metadata["authors"],
            "categories": metadata["categories"],
            "published_date": metadata["published_date"],
            "pdf_url": metadata["pdf_url"],
            "page_count": content["page_count"],
            "chunk_count": len(embedded["documents"]),
            "table_count": len(content["tables"]),
            "figure_count": len(content["figures"]),
        }
        await self._store_paper_metadata(paper_data)

        return IngestionResult(
            paper_id=paper_id,
            title=metadata["title"],
            chunks_created=len(embedded["documents"]),
            tables_extracted=len(content["tables"]),
            figures_extracted=len(content["figures"]),
            status="success",
        )

    async def run_batch(self, arxiv_ids: List[str]) -> List[IngestionResult]:
        """Ingest multiple papers concurrently."""
        tasks = [self.run(aid) for aid in arxiv_ids]
        return await asyncio.gather(*tasks)


class PubMedIngestionPipeline(BaseIngestionPipeline):
    """
    PubMed paper ingestion pipeline.

    Uses NCBI E-utilities API to fetch papers.
    """

    PUBMED_API_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    async def fetch_paper(self, pmid: str) -> Optional[Dict[str, Any]]:
        """Fetch paper from PubMed."""
        # Fetch summary
        summary_url = f"{self.PUBMED_API_BASE}/esummary.fcgi"
        params = {
            "db": "pubmed",
            "id": pmid,
            "retmode": "json",
        }

        async with self.session.get(summary_url, params=params) as resp:
            if resp.status != 200:
                return None
            data = await resp.json()

        result = data.get("result", {}).get(pmid)
        if not result:
            return None

        # Fetch abstract
        fetch_url = f"{self.PUBMED_API_BASE}/efetch.fcgi"
        fetch_params = {
            "db": "pubmed",
            "id": pmid,
            "retmode": "xml",
            "rettype": "abstract",
        }

        async with self.session.get(fetch_url, params=fetch_params) as resp:
            abstract = ""
            if resp.status == 200:
                abstract = await resp.text()

        return {
            "pmid": pmid,
            "title": result.get("title", ""),
            "abstract": abstract,
            "authors": [a.get("name", "") for a in result.get("authors", [])],
            "journal": result.get("fulljournalname", ""),
            "pub_date": result.get("pubdate", ""),
            "doi": result.get("elocationid", "").replace("doi: ", ""),
            "source": "pubmed",
        }

    async def run(self, pmid: str) -> IngestionResult:
        """Ingest a PubMed paper."""
        metadata = await self.fetch_paper(pmid)
        if not metadata:
            return IngestionResult(
                paper_id="",
                title="",
                chunks_created=0,
                tables_extracted=0,
                figures_extracted=0,
                status="failed",
                error=f"Paper {pmid} not found",
            )

        paper_id = self._generate_paper_id("pubmed", pmid)

        # For PubMed, we typically only have abstract unless we have full text access
        # Create document from abstract
        doc = Document(
            content=f"Title: {metadata['title']}\n\nAbstract: {metadata['abstract']}",
            meta={
                "paper_id": paper_id,
                "source": "pubmed",
                "pmid": pmid,
                "title": metadata["title"],
                "authors": metadata["authors"],
                "journal": metadata["journal"],
                "pub_date": metadata["pub_date"],
                "doi": metadata["doi"],
                "content_type": "text",
            },
            id=f"{paper_id}_text",
        )

        # Chunk and embed
        chunked = self.chunker.run(documents=[doc])
        embedded = self.embedder.run(documents=chunked["documents"])

        await self._store_chunks(paper_id, embedded["documents"])

        paper_data = {
            "id": paper_id,
            "source": "pubmed",
            "source_id": pmid,
            "title": metadata["title"],
            "abstract": metadata["abstract"],
            "authors": metadata["authors"],
            "journal": metadata["journal"],
            "published_date": metadata["pub_date"],
            "doi": metadata["doi"],
            "chunk_count": len(embedded["documents"]),
        }
        await self._store_paper_metadata(paper_data)

        return IngestionResult(
            paper_id=paper_id,
            title=metadata["title"],
            chunks_created=len(embedded["documents"]),
            tables_extracted=0,
            figures_extracted=0,
            status="success",
        )


class PatentIngestionPipeline(BaseIngestionPipeline):
    """
    Patent document ingestion pipeline.

    Fetches from Google Patents or USPTO bulk data.
    """

    GOOGLE_PATENTS_API = "https://patents.googleapis.com/v1/patents"

    async def fetch_patent(self, patent_number: str) -> Optional[Dict[str, Any]]:
        """Fetch patent from Google Patents API."""
        # Note: Google Patents API requires API key
        # This is a placeholder implementation
        url = f"{self.GOOGLE_PATENTS_API}/{patent_number}"

        async with self.session.get(url) as resp:
            if resp.status != 200:
                return None
            return await resp.json()

    async def run(self, patent_number: str) -> IngestionResult:
        """Ingest a patent."""
        metadata = await self.fetch_patent(patent_number)
        if not metadata:
            return IngestionResult(
                paper_id="",
                title="",
                chunks_created=0,
                tables_extracted=0,
                figures_extracted=0,
                status="failed",
                error=f"Patent {patent_number} not found",
            )

        paper_id = self._generate_paper_id("patent", patent_number)

        # Patent documents have structured sections
        # claims, description, abstract, drawings
        sections = []
        if metadata.get("abstract"):
            sections.append(f"Abstract: {metadata['abstract']}")
        if metadata.get("claims"):
            sections.append(f"Claims: {metadata['claims']}")
        if metadata.get("description"):
            sections.append(f"Description: {metadata['description']}")

        doc = Document(
            content="\n\n".join(sections),
            meta={
                "paper_id": paper_id,
                "source": "patent",
                "patent_number": patent_number,
                "title": metadata.get("title", ""),
                "inventors": metadata.get("inventors", []),
                "assignee": metadata.get("assignee", ""),
                "filing_date": metadata.get("filing_date", ""),
                "publication_date": metadata.get("publication_date", ""),
                "content_type": "text",
            },
            id=f"{paper_id}_text",
        )

        chunked = self.chunker.run(documents=[doc])
        embedded = self.embedder.run(documents=chunked["documents"])

        await self._store_chunks(paper_id, embedded["documents"])

        paper_data = {
            "id": paper_id,
            "source": "patent",
            "source_id": patent_number,
            "title": metadata.get("title", ""),
            "abstract": metadata.get("abstract", ""),
            "authors": metadata.get("inventors", []),
            "chunk_count": len(embedded["documents"]),
        }
        await self._store_paper_metadata(paper_data)

        return IngestionResult(
            paper_id=paper_id,
            title=metadata.get("title", ""),
            chunks_created=len(embedded["documents"]),
            tables_extracted=0,
            figures_extracted=0,
            status="success",
        )


class WebIngestionPipeline(BaseIngestionPipeline):
    """
    Web page ingestion pipeline.

    Fetches and extracts content from URLs.
    """

    async def fetch_page(self, url: str) -> Optional[Dict[str, Any]]:
        """Fetch web page content."""
        async with self.session.get(url) as resp:
            if resp.status != 200:
                return None

            html = await resp.text()

            # Extract main content (simplified - use trafilatura or readability)
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, "html.parser")

            # Remove scripts and styles
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()

            # Get text
            text = soup.get_text(separator="\n", strip=True)

            # Get title
            title = soup.title.string if soup.title else url

            return {
                "url": url,
                "title": title,
                "content": text,
                "html": html,
            }

    async def run(self, url: str) -> IngestionResult:
        """Ingest a web page."""
        metadata = await self.fetch_page(url)
        if not metadata:
            return IngestionResult(
                paper_id="",
                title="",
                chunks_created=0,
                tables_extracted=0,
                figures_extracted=0,
                status="failed",
                error=f"Failed to fetch {url}",
            )

        paper_id = self._generate_paper_id("web", url)

        doc = Document(
            content=metadata["content"],
            meta={
                "paper_id": paper_id,
                "source": "web",
                "url": url,
                "title": metadata["title"],
                "content_type": "text",
            },
            id=f"{paper_id}_text",
        )

        chunked = self.chunker.run(documents=[doc])
        embedded = self.embedder.run(documents=chunked["documents"])

        await self._store_chunks(paper_id, embedded["documents"])

        paper_data = {
            "id": paper_id,
            "source": "web",
            "source_id": url,
            "title": metadata["title"],
            "url": url,
            "chunk_count": len(embedded["documents"]),
        }
        await self._store_paper_metadata(paper_data)

        return IngestionResult(
            paper_id=paper_id,
            title=metadata["title"],
            chunks_created=len(embedded["documents"]),
            tables_extracted=0,
            figures_extracted=0,
            status="success",
        )


class LocalPDFIngestionPipeline(BaseIngestionPipeline):
    """
    Local PDF ingestion pipeline.

    Processes PDF files from local filesystem.
    """

    async def extract_pdf_content(self, pdf_bytes: bytes) -> Dict[str, Any]:
        """Extract text, tables, figures from PDF."""
        import fitz

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")

        full_text = []
        tables = []
        figures = []

        for page_num, page in enumerate(doc):
            # Extract text
            text = page.get_text()
            full_text.append(f"[Page {page_num + 1}]\n{text}")

            # Extract tables (simplified - use table detection)
            tabs = page.find_tables()
            for table in tabs:
                tables.append({
                    "page": page_num + 1,
                    "bbox": table.bbox,
                    "data": table.extract(),
                })

            # Extract images
            images = page.get_images(full=True)
            for img in images:
                figures.append({
                    "page": page_num + 1,
                    "xref": img[0],
                })

        return {
            "text": "\n\n".join(full_text),
            "tables": tables,
            "figures": figures,
            "page_count": len(doc),
        }

    async def run(self, file_path: str) -> IngestionResult:
        """Ingest a local PDF file."""
        import os

        if not os.path.exists(file_path):
            return IngestionResult(
                paper_id="",
                title="",
                chunks_created=0,
                tables_extracted=0,
                figures_extracted=0,
                status="failed",
                error=f"File not found: {file_path}",
            )

        filename = os.path.basename(file_path)
        paper_id = self._generate_paper_id("local", filename)

        # Read PDF
        with open(file_path, "rb") as f:
            pdf_bytes = f.read()

        # Extract content
        content = await self.extract_pdf_content(pdf_bytes)

        # Create documents (similar to ArXiv)
        documents = []

        text_doc = Document(
            content=content["text"],
            meta={
                "paper_id": paper_id,
                "source": "local",
                "filename": filename,
                "file_path": file_path,
                "title": filename,
                "content_type": "text",
            },
            id=f"{paper_id}_text",
        )
        documents.append(text_doc)

        for i, table in enumerate(content["tables"]):
            table_doc = Document(
                content=f"Table {i+1} (Page {table['page']}):\n{table['data']}",
                meta={
                    "paper_id": paper_id,
                    "source": "local",
                    "content_type": "table",
                    "page_number": table["page"],
                    "table_index": i,
                },
                id=f"{paper_id}_table_{i}",
            )
            documents.append(table_doc)

        for i, figure in enumerate(content["figures"]):
            figure_doc = Document(
                content=f"Figure {i+1} (Page {figure['page']})",
                meta={
                    "paper_id": paper_id,
                    "source": "local",
                    "content_type": "figure",
                    "page_number": figure["page"],
                    "figure_index": i,
                },
                id=f"{paper_id}_figure_{i}",
            )
            documents.append(figure_doc)

        # Chunk and embed
        chunked = self.chunker.run(documents=documents)
        embedded = self.embedder.run(documents=chunked["documents"])

        await self._store_chunks(paper_id, embedded["documents"])

        paper_data = {
            "id": paper_id,
            "source": "local",
            "source_id": filename,
            "title": filename,
            "file_path": file_path,
            "page_count": content["page_count"],
            "chunk_count": len(embedded["documents"]),
            "table_count": len(content["tables"]),
            "figure_count": len(content["figures"]),
        }
        await self._store_paper_metadata(paper_data)

        return IngestionResult(
            paper_id=paper_id,
            title=filename,
            chunks_created=len(embedded["documents"]),
            tables_extracted=len(content["tables"]),
            figures_extracted=len(content["figures"]),
            status="success",
        )


# Factory for creating pipelines
class IngestionPipelineFactory:
    """Factory for creating ingestion pipelines."""

    _pipelines = {
        "arxiv": ArXivIngestionPipeline,
        "pubmed": PubMedIngestionPipeline,
        "patent": PatentIngestionPipeline,
        "web": WebIngestionPipeline,
        "local": LocalPDFIngestionPipeline,
    }

    @classmethod
    def create(cls, source: str, document_store, **kwargs) -> BaseIngestionPipeline:
        """Create pipeline for source."""
        pipeline_class = cls._pipelines.get(source.lower())
        if not pipeline_class:
            raise ValueError(f"Unknown source: {source}")
        return pipeline_class(document_store, **kwargs)

    @classmethod
    def register(cls, source: str, pipeline_class: type):
        """Register custom pipeline."""
        cls._pipelines[source.lower()] = pipeline_class