"""
Paper repositories for academic documents.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import select, func, and_, or_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from haystack_research.storage.database import Base
from haystack_research.storage.models.paper import (
    Paper, PaperChunk, PaperTable, PaperFigure,
    SourceType, PaperStatus
)
from haystack_research.storage.repositories.base import BaseRepository


class PaperRepository(BaseRepository[Paper]):
    """Repository for Paper operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Paper)

    async def get_by_source_id(self, source: SourceType, source_id: str) -> Optional[Paper]:
        """Get paper by source and source_id."""
        result = await self.session.execute(
            select(Paper).where(
                and_(Paper.source == source, Paper.source_id == source_id)
            )
        )
        return result.scalar_one_or_none()

    async def get_by_doi(self, doi: str) -> Optional[Paper]:
        """Get paper by DOI."""
        result = await self.session.execute(
            select(Paper).where(Paper.doi == doi)
        )
        return result.scalar_one_or_none()

    async def get_by_status(
        self, status: PaperStatus, limit: int = 100, offset: int = 0
    ) -> List[Paper]:
        """Get papers by status."""
        result = await self.session.execute(
            select(Paper)
            .where(Paper.status == status)
            .order_by(Paper.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(result.scalars().all())

    async def get_by_domain(
        self, domain: str, limit: int = 100, offset: int = 0
    ) -> List[Paper]:
        """Get papers by domain/category."""
        result = await self.session.execute(
            select(Paper)
            .where(Paper.categories.contains([domain]))
            .order_by(Paper.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(result.scalars().all())

    async def get_recent(
        self, days: int = 7, limit: int = 100
    ) -> List[Paper]:
        """Get recently added papers."""
        from datetime import datetime, timedelta
        cutoff = datetime.utcnow() - timedelta(days=days)
        result = await self.session.execute(
            select(Paper)
            .where(Paper.created_at >= cutoff)
            .order_by(Paper.created_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def search_by_title(
        self, query: str, limit: int = 20
    ) -> List[Paper]:
        """Search papers by title (ILIKE)."""
        result = await self.session.execute(
            select(Paper)
            .where(Paper.title.ilike(f"%{query}%"))
            .order_by(Paper.citation_count.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_stats(self) -> Dict[str, Any]:
        """Get paper statistics."""
        total = await self.count()

        by_source = await self.session.execute(
            select(Paper.source, func.count(Paper.id))
            .group_by(Paper.source)
        )
        source_stats = dict(by_source.all())

        by_status = await self.session.execute(
            select(Paper.status, func.count(Paper.id))
            .group_by(Paper.status)
        )
        status_stats = dict(by_status.all())

        by_year = await self.session.execute(
            select(Paper.year, func.count(Paper.id))
            .where(Paper.year.is_not(None))
            .group_by(Paper.year)
            .order_by(Paper.year.desc())
        )
        year_stats = dict(by_year.all())

        return {
            "total_papers": total,
            "by_source": source_stats,
            "by_status": status_stats,
            "by_year": year_stats,
        }


class PaperChunkRepository(BaseRepository[PaperChunk]):
    """Repository for PaperChunk operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, PaperChunk)

    async def get_by_paper(self, paper_id: UUID) -> List[PaperChunk]:
        """Get all chunks for a paper."""
        result = await self.session.execute(
            select(PaperChunk)
            .where(PaperChunk.paper_id == paper_id)
            .order_by(PaperChunk.chunk_index)
        )
        return list(result.scalars().all())

    async def get_with_embeddings(
        self, paper_id: UUID, limit: int = 100
    ) -> List[PaperChunk]:
        """Get chunks with embeddings for a paper."""
        result = await self.session.execute(
            select(PaperChunk)
            .where(
                and_(
                    PaperChunk.paper_id == paper_id,
                    PaperChunk.embedding.is_not(None)
                )
            )
            .limit(limit)
        )
        return list(result.scalars().all())


class PaperTableRepository(BaseRepository[PaperTable]):
    """Repository for PaperTable operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, PaperTable)

    async def get_by_paper(self, paper_id: UUID) -> List[PaperTable]:
        """Get all tables for a paper."""
        result = await self.session.execute(
            select(PaperTable)
            .where(PaperTable.paper_id == paper_id)
            .order_by(PaperTable.table_index)
        )
        return list(result.scalars().all())


class PaperFigureRepository(BaseRepository[PaperFigure]):
    """Repository for PaperFigure operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, PaperFigure)

    async def get_by_paper(self, paper_id: UUID) -> List[PaperFigure]:
        """Get all figures for a paper."""
        result = await self.session.execute(
            select(PaperFigure)
            .where(PaperFigure.paper_id == paper_id)
            .order_by(PaperFigure.figure_index)
        )
        return list(result.scalars().all())