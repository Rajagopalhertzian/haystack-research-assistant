"""
Academic-aware Document Chunkers.

Specialized chunkers for academic papers that preserve:
- Section structure (abstract, intro, methods, results, discussion)
- Table and figure contexts
- Citation markers
- Mathematical formulas
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from haystack import Document, component
from haystack.components.preprocessors import DocumentSplitter


@dataclass
class AcademicChunk:
    """Represents a chunk with academic metadata."""
    content: str
    section_type: str  # abstract, introduction, methods, results, discussion, conclusion, references, other
    section_title: Optional[str] = None
    page_number: Optional[int] = None
    contains_table: bool = False
    contains_figure: bool = False
    contains_formula: bool = False
    citations: List[str] = None
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.citations is None:
            self.citations = []
        if self.metadata is None:
            self.metadata = {}


class AcademicSectionSplitter:
    """
    Splitter that understands academic paper structure.
    Identifies sections and preserves their boundaries.
    """

    # Common academic section headers (case insensitive)
    SECTION_PATTERNS = [
        (r"^\s*(abstract|summary)\s*$", "abstract"),
        (r"^\s*(introduction|background|related work)\s*$", "introduction"),
        (r"^\s*(methodology|methods|approach|experimental setup)\s*$", "methods"),
        (r"^\s*(results|findings|experiments|evaluation)\s*$", "results"),
        (r"^\s*(discussion|analysis|interpretation)\s*$", "discussion"),
        (r"^\s*(conclusion|conclusions|future work|limitations)\s*$", "conclusion"),
        (r"^\s*(references|bibliography|works cited)\s*$", "references"),
        (r"^\s*(appendix|appendices|supplementary)\s*$", "appendix"),
        (r"^\s*(\d+\.?\s+[A-Z][a-z]+)\s*$", "numbered_section"),  # "1. Introduction"
        (r"^\s*([A-Z][A-Z\s]{2,})\s*$", "uppercase_section"),  # "INTRODUCTION"
    ]

    # Citation patterns
    CITATION_PATTERNS = [
        r"\[\d+(?:,\s*\d+)*\]",  # [1], [1,2,3]
        r"\(\w+,\s*\d{4}\)",  # (Author, 2024)
        r"\[\w+\d*\]",  # [Smith2024]
    ]

    # Table/figure patterns
    TABLE_PATTERN = r"(table|tab\.)\s*\d+"
    FIGURE_PATTERN = r"(figure|fig\.)\s*\d+"
    FORMULA_PATTERN = r"\$[^$]+\$|\\\[.*?\\\]|\\\(.*?\\\)"

    def __init__(self):
        self.compiled_section_patterns = [
            (re.compile(pattern, re.IGNORECASE | re.MULTILINE), section_type)
            for pattern, section_type in self.SECTION_PATTERNS
        ]
        self.compiled_citation_patterns = [
            re.compile(pattern) for pattern in self.CITATION_PATTERNS
        ]
        self.table_regex = re.compile(self.TABLE_PATTERN, re.IGNORECASE)
        self.figure_regex = re.compile(self.FIGURE_PATTERN, re.IGNORECASE)
        self.formula_regex = re.compile(self.FORMULA_PATTERN, re.DOTALL)

    def identify_sections(self, text: str) -> List[Dict[str, Any]]:
        """Identify section boundaries in text."""
        lines = text.split("\n")
        sections = []
        current_section = "other"
        current_title = None
        section_start = 0

        for i, line in enumerate(lines):
            # Check for section header
            matched = False
            for pattern, section_type in self.compiled_section_patterns:
                if pattern.match(line.strip()):
                    # Save previous section
                    if i > section_start:
                        sections.append({
                            "type": current_section,
                            "title": current_title,
                            "start": section_start,
                            "end": i,
                            "lines": lines[section_start:i],
                        })

                    current_section = section_type
                    current_title = line.strip()
                    section_start = i
                    matched = True
                    break

            if not matched and i == len(lines) - 1:
                # Last section
                sections.append({
                    "type": current_section,
                    "title": current_title,
                    "start": section_start,
                    "end": i + 1,
                    "lines": lines[section_start:],
                })

        return sections

    def extract_citations(self, text: str) -> List[str]:
        """Extract citation markers from text."""
        citations = []
        for pattern in self.compiled_citation_patterns:
            citations.extend(pattern.findall(text))
        return list(set(citations))

    def has_table(self, text: str) -> bool:
        """Check if text contains table reference."""
        return bool(self.table_regex.search(text))

    def has_figure(self, text: str) -> bool:
        """Check if text contains figure reference."""
        return bool(self.figure_regex.search(text))

    def has_formula(self, text: str) -> bool:
        """Check if text contains mathematical formulas."""
        return bool(self.formula_regex.search(text))


@component
class AcademicDocumentSplitter:
    """
    Haystack component for splitting academic documents.
    Preserves section structure and extracts metadata.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        respect_sections: bool = True,
        min_chunk_size: int = 100,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.respect_sections = respect_sections
        self.min_chunk_size = min_chunk_size
        self.section_splitter = AcademicSectionSplitter()
        self.fallback_splitter = DocumentSplitter(
            split_by="sentence",
            split_length=chunk_size,
            split_overlap=chunk_overlap,
        )

    @component.output_types(documents=List[Document])
    def run(self, documents: List[Document]) -> Dict[str, List[Document]]:
        """Split documents preserving academic structure."""
        output_docs = []

        for doc in documents:
            if self.respect_sections:
                chunks = self._split_with_sections(doc)
            else:
                chunks = self._split_fallback(doc)

            for chunk in chunks:
                # Create new document with chunk metadata
                chunk_doc = Document(
                    content=chunk.content,
                    meta={
                        **doc.meta,
                        "section_type": chunk.section_type,
                        "section_title": chunk.section_title,
                        "page_number": chunk.page_number,
                        "contains_table": chunk.contains_table,
                        "contains_figure": chunk.contains_figure,
                        "contains_formula": chunk.contains_formula,
                        "citations": chunk.citations,
                        "chunk_metadata": chunk.metadata,
                    },
                    id=f"{doc.id}_chunk_{len(output_docs)}",
                )
                output_docs.append(chunk_doc)

        return {"documents": output_docs}

    def _split_with_sections(self, doc: Document) -> List[AcademicChunk]:
        """Split document by academic sections."""
        text = doc.content
        sections = self.section_splitter.identify_sections(text)
        chunks = []

        for section in sections:
            section_text = "\n".join(section["lines"])

            # Further split large sections
            if len(section_text) > self.chunk_size:
                sub_chunks = self._split_text(section_text)
                for sub_chunk in sub_chunks:
                    chunks.append(AcademicChunk(
                        content=sub_chunk,
                        section_type=section["type"],
                        section_title=section["title"],
                        citations=self.section_splitter.extract_citations(sub_chunk),
                        contains_table=self.section_splitter.has_table(sub_chunk),
                        contains_figure=self.section_splitter.has_figure(sub_chunk),
                        contains_formula=self.section_splitter.has_formula(sub_chunk),
                    ))
            else:
                chunks.append(AcademicChunk(
                    content=section_text,
                    section_type=section["type"],
                    section_title=section["title"],
                    citations=self.section_splitter.extract_citations(section_text),
                    contains_table=self.section_splitter.has_table(section_text),
                    contains_figure=self.section_splitter.has_figure(section_text),
                    contains_formula=self.section_splitter.has_formula(section_text),
                ))

        return chunks

    def _split_fallback(self, doc: Document) -> List[AcademicChunk]:
        """Fallback to standard splitting."""
        result = self.fallback_splitter.run(documents=[doc])
        chunks = []

        for d in result["documents"]:
            chunks.append(AcademicChunk(
                content=d.content,
                section_type="other",
                citations=self.section_splitter.extract_citations(d.content),
                contains_table=self.section_splitter.has_table(d.content),
                contains_figure=self.section_splitter.has_figure(d.content),
                contains_formula=self.section_splitter.has_formula(d.content),
            ))

        return chunks

    def _split_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks."""
        words = text.split()
        chunks = []

        for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
            chunk_words = words[i:i + self.chunk_size]
            if len(chunk_words) >= self.min_chunk_size:
                chunks.append(" ".join(chunk_words))

        return chunks


@component
class TableAwareChunker:
    """
    Chunker that preserves table structure and context.
    Extracts tables with surrounding context for better retrieval.
    """

    def __init__(
        self,
        context_sentences: int = 3,
        max_table_size: int = 2000,
    ):
        self.context_sentences = context_sentences
        self.max_table_size = max_table_size
        self.table_pattern = re.compile(
            r"(?:Table|Tab\.)\s*\d+[:\s]*.*?(?:\n\s*\n|$)",
            re.IGNORECASE | re.DOTALL
        )

    @component.output_types(documents=List[Document])
    def run(self, documents: List[Document]) -> Dict[str, List[Document]]:
        """Extract tables with context."""
        output_docs = []

        for doc in documents:
            # Find tables in document
            tables = self.table_pattern.findall(doc.content)

            if tables:
                # Create separate documents for tables with context
                for i, table in enumerate(tables):
                    # Get surrounding context
                    context = self._get_context(doc.content, table)
                    table_doc = Document(
                        content=f"Table {i+1}:\n{table}\n\nContext:\n{context}",
                        meta={
                            **doc.meta,
                            "content_type": "table",
                            "table_index": i,
                            "has_context": True,
                        },
                        id=f"{doc.id}_table_{i}",
                    )
                    output_docs.append(table_doc)

            # Also keep original document
            output_docs.append(doc)

        return {"documents": output_docs}

    def _get_context(self, text: str, table: str) -> str:
        """Get surrounding sentences as context."""
        # Find table position
        pos = text.find(table)
        if pos == -1:
            return ""

        # Get text before and after
        before = text[max(0, pos - 500):pos]
        after = text[pos + len(table):pos + len(table) + 500]

        # Extract sentences
        sentences = re.split(r"[.!?]+", before + after)
        return " ".join(sentences[-self.context_sentences:])


@component
class FigureAwareChunker:
    """
    Chunker that preserves figure captions and references.
    """

    def __init__(self, context_sentences: int = 3):
        self.context_sentences = context_sentences
        self.figure_pattern = re.compile(
            r"(?:Figure|Fig\.)\s*\d+[:\s]*.*?(?:\n\s*\n|$)",
            re.IGNORECASE | re.DOTALL
        )

    @component.output_types(documents=List[Document])
    def run(self, documents: List[Document]) -> Dict[str, List[Document]]:
        """Extract figures with captions."""
        output_docs = []

        for doc in documents:
            figures = self.figure_pattern.findall(doc.content)

            for i, figure in enumerate(figures):
                context = self._get_context(doc.content, figure)
                figure_doc = Document(
                    content=f"Figure {i+1}:\n{figure}\n\nContext:\n{context}",
                    meta={
                        **doc.meta,
                        "content_type": "figure",
                        "figure_index": i,
                        "has_context": True,
                    },
                    id=f"{doc.id}_figure_{i}",
                )
                output_docs.append(figure_doc)

            output_docs.append(doc)

        return {"documents": output_docs}

    def _get_context(self, text: str, figure: str) -> str:
        """Get surrounding sentences as context."""
        pos = text.find(figure)
        if pos == -1:
            return ""

        before = text[max(0, pos - 500):pos]
        after = text[pos + len(figure):pos + len(figure) + 500]
        sentences = re.split(r"[.!?]+", before + after)
        return " ".join(sentences[-self.context_sentences:])