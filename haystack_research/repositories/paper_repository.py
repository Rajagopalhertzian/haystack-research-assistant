"""
Paper repository for Haystack Research Assistant.
"""

from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import select, func, or_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from haystack_research.models.paper import Paper, PaperChunk, Table, Figure, Citation
from haystack_research.repositories.base import BaseRepository


class PaperRepository(BaseRepository[Paper]):
    """Repository for paper operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Paper)

    async def get_by_arxiv_id(self, arxiv_id: str) -> Optional[Paper]:
        """Get paper by ArXiv ID."""
        result = await self.session.execute(
            select(Paper).where(Paper.arxiv_id == arxiv_id)
        )
        return result.scalar_one_or_none()

    async def get_by_pmid(self, pmid: str) -> Optional[Paper]:
        """Get paper by PubMed ID."""
        result = await self.session.execute(
            select(Paper).where(Paper.pmid == pmid)
        )
        return result.scalar_one_or_none()

    async def get_by_doi(self, doi: str) -> Optional[Paper]:
        """Get paper by DOI."""
        result = await self.session.execute(
            select(Paper).where(Paper.doi == doi)
        )
        return result.scalar_one_or_none()

    async def search(
        self,
        query: Optional[str] = None,
        source: Optional[str] = None,
        year: Optional[int] = None,
        categories: Optional[List[str]] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> List[Paper]:
        """Search papers with filters."""
        stmt = select(Paper)

        if query:
            stmt = stmt.where(
                or_(
                    Paper.title.ilike(f"%{query}%"),
                    Paper.abstract.ilike(f"%{query}%"),
                )
            )

        if source:
            stmt = stmt.where(Paper.source == source)

        if year:
            stmt = stmt.where(Paper.year == year)

        if categories:
            # JSON array contains any of the categories
            for cat in categories:
                stmt = stmt.where(Paper.categories.contains([cat]))

        stmt = stmt.order_by(Paper.created_at.desc()).limit(limit).offset(offset)

        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_with_details(self, paper_id: UUID) -> Optional[Paper]:
        """Get paper with all related data."""
        result = await self.session.execute(
            select(Paper)
            .options(
                selectinload(Paper.chunks),
                selectinload(Paper.tables),
                selectinload(Paper.figures),
                selectinload(Paper.citing_citations),
                selectinload(Paper.cited_citations),
            )
            .where(Paper.id == paper_id)
        )
        return result.scalar_one_or_none()

    async def get_papers_with_stats(self, limit: int = 20, offset: int = 0) -> List[Dict[str, Any]]:
        """Get papers with computed statistics."""
        # This would be better as a materialized view or a custom query
        papers = await self.get_all(limit=limit, offset=offset)

        results = []
        for paper in papers:
            # Get counts
            chunks_count = await self.session.execute(
                select(func.count(PaperChunk.id)).where(PaperChunk.paper_id == paper.id)
            )
            tables_count = await self.session.execute(
                select(func.count(Table.id)).where(Table.paper_id == paper.id)
            )
            figures_count = await self.session.execute(
                select(func.count(Figure.id)).where(Figure.paper_id == paper.id)
            )

            results.append({
                "paper": paper,
                "chunk_count": chunks_count.scalar_one(),
                "table_count": tables_count.scalar_one(),
                "figure_count": figures_count.scalar_one(),
            })

        return results

    async def get_by_source_and_identifier(
        self, source: str, identifier: str
    ) -> Optional[Paper]:
        """Get paper by source and identifier."""
        if source == "arxiv":
            return await self.get_by_arxiv_id(identifier)
        elif source == "pubmed":
            return await self.get_by_pmid(identifier)
        elif source == "patent":
            result = await self.session.execute(
                select(Paper).where(Paper.patent_id == identifier)
            )
            return result.scalar_one_or_none()
        elif source == "doi":
            return await self.get_by_doi(identifier)
        return None

    async def batch_create(self, papers: List[Dict[str, Any]]) -> List[Paper]:
        """Batch create papers."""
        instances = [Paper(**p) for p in papers]
        self.session.add_all(instances)
        await self.session.flush()
        for instance in instances:
            await self.session.refresh(instance)
        return instances


class PaperChunkRepository(BaseRepository[PaperChunk]):
    """Repository for paper chunk operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, PaperChunk)

    async def get_by_paper(self, paper_id: UUID, limit: int = 100) -> List[PaperChunk]:
        """Get chunks for a paper."""
        result = await self.session.execute(
            select(PaperChunk)
            .where(PaperChunk.paper_id == paper_id)
            .order_by(PaperChunk.chunk_index)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_by_modality(
        self, paper_id: UUID, modality: str
    ) -> List[PaperChunk]:
        """Get chunks by modality."""
        result = await self.session.execute(
            select(PaperChunk)
            .where(PaperChunk.paper_id == paper_id)
            .where(PaperChunk.modality == modality)
        )
        return list(result.scalars().all())


class TableRepository(BaseRepository[Table]):
    """Repository for table operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Table)

    async def get_by_paper(self, paper_id: UUID) -> List[Table]:
        """Get tables for a paper."""
        result = await self.session.execute(
            select(Table)
            .where(Table.paper_id == paper_id)
            .order_by(Table.page_number, Table.table_index)
        )
        return list(result.scalars().all())


class FigureRepository(BaseRepository[Figure]):
    """Repository for figure operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Figure)

    async def get_by_paper(self, paper_id: UUID) -> List[Figure]:
        """Get figures for a paper."""
        result = await self.session.execute(
            select(Figure)
            .where(Figure.paper_id == paper_id)
            .order_by(Figure.page_number, Figure.figure_index)
        )
        return list(result.scalars().all())


class CitationRepository(BaseRepository[Citation]):
    """Repository for citation operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Citation)

    async def get_citing(self, paper_id: UUID) -> List[Citation]:
        """Get citations where this paper is the citing paper."""
        result = await self.session.execute(
            select(Citation).where(Citation.citing_paper_id == paper_id)
        )
        return list(result.scalars().all())

    async def get_cited(self, paper_id: UUID) -> List[Citation]:
        """Get citations where this paper is the cited paper."""
        result = await self.session.execute(
            select(Citation).where(Citation.cited_paper_id == paper_id)
        )
        return list(result.scalars().all())

    async def get_cocited(self, paper_id: UUID, limit: int = 50) -> List[UUID]:
        """Get papers that are co-cited with this paper."""
        # Find papers that cite the same papers as this paper
        result = await self.session.execute(
            select(Citation.citing_paper_id)
            .where(Citation.cited_paper_id.in_(
                select(Citation.cited_paper_id).where(Citation.citing_paper_id == paper_id)
            ))
            .where(Citation.citing_paper_id != paper_id)
            .distinct()
            .limit(limit)
        )
        return [row[0] for row in result.all()]