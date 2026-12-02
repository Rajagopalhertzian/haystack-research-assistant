"""
Feedback repository for Haystack Research Assistant.
"""

from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from haystack_research.models.feedback import Feedback, FeedbackRating
from haystack_research.models.job import ResearchJob
from haystack_research.repositories.base import BaseRepository


class FeedbackRepository(BaseRepository[Feedback]):
    """Repository for feedback operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Feedback)

    async def get_by_job(self, job_id: UUID) -> Optional[Feedback]:
        """Get feedback for a job."""
        result = await self.session.execute(
            select(Feedback).where(Feedback.job_id == job_id)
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

    async def get_stats(self) -> Dict[str, Any]:
        """Get feedback statistics."""
        total_result = await self.session.execute(
            select(func.count(Feedback.id))
        )
        total = total_result.scalar_one()

        if total == 0:
            return {
                "total_feedback": 0,
                "average_rating": 0.0,
                "rating_distribution": {},
            }

        # Average rating
        avg_result = await self.session.execute(
            select(func.avg(Feedback.rating))
        )
        avg_rating = avg_result.scalar_one() or 0.0

        # Rating distribution
        dist_result = await self.session.execute(
            select(Feedback.rating, func.count(Feedback.id))
            .group_by(Feedback.rating)
        )
        rating_dist = {int(r): c for r, c in dist_result.all()}

        # Optional metrics
        optional_metrics = {}
        for metric in ["citation_accuracy", "completeness", "clarity", "usefulness"]:
            metric_result = await self.session.execute(
                select(func.avg(getattr(Feedback, metric)))
                .where(getattr(Feedback, metric).is_not(None))
            )
            val = metric_result.scalar_one()
            if val is not None:
                optional_metrics[f"average_{metric}"] = val

        return {
            "total_feedback": total,
            "average_rating": float(avg_rating),
            "rating_distribution": rating_dist,
            **optional_metrics,
        }

    async def get_recent(self, limit: int = 10) -> List[Feedback]:
        """Get recent feedback."""
        result = await self.session.execute(
            select(Feedback)
            .order_by(Feedback.created_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_for_jobs(self, job_ids: List[UUID]) -> List[Feedback]:
        """Get feedback for multiple jobs."""
        if not job_ids:
            return []

        result = await self.session.execute(
            select(Feedback).where(Feedback.job_id.in_(job_ids))
        )
        return list(result.scalars().all())