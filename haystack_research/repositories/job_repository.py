"""
Job repository for Haystack Research Assistant.
"""

from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from haystack_research.models.job import ResearchJob, JobEvent, JobStatus
from haystack_research.repositories.base import BaseRepository


class JobRepository(BaseRepository[ResearchJob]):
    """Repository for research job operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, ResearchJob)

    async def get_pending_jobs(self, limit: int = 10) -> List[ResearchJob]:
        """Get pending jobs for processing."""
        result = await self.session.execute(
            select(ResearchJob)
            .where(ResearchJob.status == JobStatus.PENDING)
            .order_by(ResearchJob.created_at)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_running_jobs(self) -> List[ResearchJob]:
        """Get currently running jobs."""
        result = await self.session.execute(
            select(ResearchJob).where(ResearchJob.status == JobStatus.RUNNING)
        )
        return list(result.scalars().all())

    async def get_by_status(
        self, status: JobStatus, limit: int = 100, offset: int = 0
    ) -> List[ResearchJob]:
        """Get jobs by status."""
        result = await self.session.execute(
            select(ResearchJob)
            .where(ResearchJob.status == status)
            .order_by(ResearchJob.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(result.scalars().all())

    async def update_status(
        self,
        job_id: UUID,
        status: JobStatus,
        progress: Optional[float] = None,
        current_step: Optional[str] = None,
        error: Optional[str] = None,
    ) -> Optional[ResearchJob]:
        """Update job status."""
        update_data = {"status": status}

        if progress is not None:
            update_data["progress"] = progress
        if current_step is not None:
            update_data["current_step"] = current_step
        if error is not None:
            update_data["error"] = error
        if status == JobStatus.RUNNING:
            from datetime import datetime
            update_data["started_at"] = datetime.utcnow()
        if status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
            from datetime import datetime
            update_data["completed_at"] = datetime.utcnow()

        return await self.update(job_id, **update_data)

    async def add_event(
        self,
        job_id: UUID,
        event_type: str,
        message: Optional[str] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> JobEvent:
        """Add an event to job."""
        event = JobEvent(
            job_id=job_id,
            event_type=event_type,
            message=message,
            data=data or {},
        )
        self.session.add(event)
        await self.session.flush()
        await self.session.refresh(event)
        return event

    async def get_events(
        self, job_id: UUID, limit: int = 100
    ) -> List[JobEvent]:
        """Get events for a job."""
        result = await self.session.execute(
            select(JobEvent)
            .where(JobEvent.job_id == job_id)
            .order_by(JobEvent.created_at)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_recent_completed(self, limit: int = 10) -> List[ResearchJob]:
        """Get recently completed jobs."""
        result = await self.session.execute(
            select(ResearchJob)
            .where(ResearchJob.status == JobStatus.COMPLETED)
            .order_by(ResearchJob.completed_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_stats(self) -> Dict[str, Any]:
        """Get job statistics."""
        total = await self.count()

        status_counts = {}
        for status in JobStatus:
            count_result = await self.session.execute(
                select(func.count(ResearchJob.id)).where(ResearchJob.status == status)
            )
            status_counts[status.value] = count_result.scalar_one()

        return {
            "total": total,
            "by_status": status_counts,
        }