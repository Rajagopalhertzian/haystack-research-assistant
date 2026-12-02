"""
Feedback repository for user feedback on research results.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import select, func, and_
from sqlalchemy.ext.asyncio import AsyncSession

from haystack_research.storage.models.feedback import Feedback
from haystack_research.storage.repositories.base import BaseRepository


class FeedbackRepository(BaseRepository[Feedback]):
    """Repository for Feedback operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Feedback)

    async def get_by_job(self, job_id: UUID) -> List[Feedback]:
        """Get all feedback for a job."""
        result = await self.session.execute(
            select(Feedback)
            .where(Feedback.job_id == job_id)
            .order_by(Feedback.created_at.desc())
        )
        return list(result.scalars().all())

    async def get_latest_by_job(self, job_id: UUID) -> Optional[Feedback]:
        """Get latest feedback for a job."""
        result = await self.session.execute(
            select(Feedback)
            .where(Feedback.job_id == job_id)
            .order_by(Feedback.created_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def get_by_user(self, user_id: str, limit: int = 50) -> List[Feedback]:
        """Get feedback by user."""
        result = await self.session.execute(
            select(Feedback)
            .where(Feedback.user_id == user_id)
            .order_by(Feedback.created_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_by_rating(self, rating: int, limit: int = 100) -> List[Feedback]:
        """Get feedback by rating."""
        result = await self.session.execute(
            select(Feedback)
            .where(Feedback.rating == rating)
            .order_by(Feedback.created_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_stats(self) -> Dict[str, Any]:
        """Get feedback statistics."""
        total = await self.count()

        by_rating = await self.session.execute(
            select(Feedback.rating, func.count(Feedback.id))
            .group_by(Feedback.rating)
        )
        rating_stats = dict(by_rating.all())

        # Quality metrics
        quality_result = await self.session.execute(
            select(
                func.avg(Feedback.helpful.cast(int)),
                func.avg(Feedback.accurate.cast(int)),
                func.avg(Feedback.complete.cast(int)),
                func.avg(Feedback.clear.cast(int)),
            )
            .where(Feedback.helpful.is_not(None))
        )
        helpful, accurate, complete, clear = quality_result.one()

        # Issue counts
        issues_result = await self.session.execute(
            select(
                func.sum(Feedback.hallucination_detected.cast(int)),
                func.count(Feedback.id),
            )
        )
        hallucinations, total_with_issues = issues_result.one()

        return {
            "total_feedback": total,
            "by_rating": rating_stats,
            "quality_scores": {
                "helpful": float(helpful or 0),
                "accurate": float(accurate or 0),
                "complete": float(complete or 0),
                "clear": float(clear or 0),
            },
            "hallucination_rate": float(hallucinations or 0) / max(total_with_issues or 1, 1),
        }

    async def get_recent_negative(self, days: int = 7, limit: int = 20) -> List[Feedback]:
        """Get recent negative feedback (rating <= 2)."""
        from datetime import datetime, timedelta
        cutoff = datetime.utcnow() - timedelta(days=days)
        result = await self.session.execute(
            select(Feedback)
            .where(
                and_(
                    Feedback.rating <= 2,
                    Feedback.created_at >= cutoff
                )
            )
            .order_by(Feedback.created_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())