"""
Research job repositories for async workflows.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import select, func, and_, desc
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from haystack_research.storage.models.job import (
    ResearchJob, ResearchJobStep, JobStatus, ResearchDepth
)
from haystack_research.storage.repositories.base import BaseRepository


class ResearchJobRepository(BaseRepository[ResearchJob]):
    """Repository for ResearchJob operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, ResearchJob)

    async def get_with_steps(self, job_id: UUID) -> Optional[ResearchJob]:
        """Get job with all steps loaded."""
        result = await self.session.execute(
            select(ResearchJob)
            .options(selectinload(ResearchJob.steps))
            .where(ResearchJob.id == job_id)
        )
        return result.scalar_one_or_none()

    async def get_by_status(
        self, status: JobStatus, limit: int = 100, offset: int = 0
    ) -> List[ResearchJob]:
        """Get jobs by status."""
        result = await self.session.execute(
            select(ResearchJob)
            .where(ResearchJob.status == status)
            .order_by(desc(ResearchJob.priority), ResearchJob.created_at)
            .limit(limit)
            .offset(offset)
        )
        return list(result.scalars().all())

    async def get_pending_jobs(self, limit: int = 50) -> List[ResearchJob]:
        """Get pending jobs ordered by priority."""
        return await self.get_by_status(JobStatus.QUEUED, limit=limit)

    async def get_running_jobs(self) -> List[ResearchJob]:
        """Get all currently running jobs."""
        running_statuses = [
            JobStatus.PLANNING, JobStatus.EXECUTING, JobStatus.CRITIQUING
        ]
        result = await self.session.execute(
            select(ResearchJob)
            .where(ResearchJob.status.in_(running_statuses))
            .order_by(desc(ResearchJob.priority), ResearchJob.started_at)
        )
        return list(result.scalars().all())

    async def get_by_domain(
        self, domain: str, limit: int = 100, offset: int = 0
    ) -> List[ResearchJob]:
        """Get jobs by domain."""
        result = await self.session.execute(
            select(ResearchJob)
            .where(ResearchJob.domain == domain)
            .order_by(desc(ResearchJob.created_at))
            .limit(limit)
            .offset(offset)
        )
        return list(result.scalars().all())

    async def update_progress(
        self, job_id: UUID, progress: int, current_step: str = None
    ) -> Optional[ResearchJob]:
        """Update job progress."""
        updates = {"progress": progress}
        if current_step:
            updates["current_step"] = current_step
        return await self.update(job_id, **updates)

    async def mark_started(self, job_id: UUID) -> Optional[ResearchJob]:
        """Mark job as started."""
        from datetime import datetime
        return await self.update(
            job_id,
            status=JobStatus.PLANNING,
            started_at=datetime.utcnow(),
        )

    async def mark_completed(
        self, job_id: UUID, result: Dict[str, Any], cost: float = 0.0
    ) -> Optional[ResearchJob]:
        """Mark job as completed."""
        from datetime import datetime
        job = await self.get_by_id(job_id)
        duration = None
        if job and job.started_at:
            duration = (datetime.utcnow() - job.started_at).total_seconds()

        return await self.update(
            job_id,
            status=JobStatus.COMPLETED,
            result=result,
            completed_at=datetime.utcnow(),
            duration_seconds=duration,
            total_cost_usd=cost,
            progress=100,
        )

    async def mark_failed(
        self, job_id: UUID, error: str
    ) -> Optional[ResearchJob]:
        """Mark job as failed."""
        from datetime import datetime
        return await self.update(
            job_id,
            status=JobStatus.FAILED,
            error_message=error,
            completed_at=datetime.utcnow(),
        )

    async def get_stats(self) -> Dict[str, Any]:
        """Get job statistics."""
        total = await self.count()

        by_status = await self.session.execute(
            select(ResearchJob.status, func.count(ResearchJob.id))
            .group_by(ResearchJob.status)
        )
        status_stats = dict(by_status.all())

        by_depth = await self.session.execute(
            select(ResearchJob.depth, func.count(ResearchJob.id))
            .group_by(ResearchJob.depth)
        )
        depth_stats = dict(by_depth.all())

        by_domain = await self.session.execute(
            select(ResearchJob.domain, func.count(ResearchJob.id))
            .where(ResearchJob.domain.is_not(None))
            .group_by(ResearchJob.domain)
        )
        domain_stats = dict(by_domain.all())

        # Cost stats
        cost_result = await self.session.execute(
            select(
                func.sum(ResearchJob.total_cost_usd),
                func.avg(ResearchJob.total_cost_usd),
                func.sum(ResearchJob.tokens_used),
            )
        )
        total_cost, avg_cost, total_tokens = cost_result.one()

        # Duration stats
        duration_result = await self.session.execute(
            select(func.avg(ResearchJob.duration_seconds))
            .where(ResearchJob.duration_seconds.is_not(None))
        )
        avg_duration = duration_result.scalar()

        return {
            "total_jobs": total,
            "by_status": status_stats,
            "by_depth": depth_stats,
            "by_domain": domain_stats,
            "total_cost_usd": float(total_cost or 0),
            "avg_cost_usd": float(avg_cost or 0),
            "total_tokens": int(total_tokens or 0),
            "avg_duration_seconds": float(avg_duration or 0),
        }


class ResearchJobStepRepository(BaseRepository[ResearchJobStep]):
    """Repository for ResearchJobStep operations."""

    def __init__(self, session: AsyncSession):
        super().__init__(session, ResearchJobStep)

    async def get_by_job(self, job_id: UUID) -> List[ResearchJobStep]:
        """Get all steps for a job."""
        result = await self.session.execute(
            select(ResearchJobStep)
            .where(ResearchJobStep.job_id == job_id)
            .order_by(ResearchJobStep.step_order)
        )
        return list(result.scalars().all())

    async def get_next_pending(self, job_id: UUID) -> Optional[ResearchJobStep]:
        """Get next pending step for a job."""
        result = await self.session.execute(
            select(ResearchJobStep)
            .where(
                and_(
                    ResearchJobStep.job_id == job_id,
                    ResearchJobStep.status == JobStatus.QUEUED
                )
            )
            .order_by(ResearchJobStep.step_order)
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def get_running_steps(self, job_id: UUID) -> List[ResearchJobStep]:
        """Get running steps for a job."""
        running_statuses = [
            JobStatus.PLANNING, JobStatus.EXECUTING, JobStatus.CRITIQUING
        ]
        result = await self.session.execute(
            select(ResearchJobStep)
            .where(
                and_(
                    ResearchJobStep.job_id == job_id,
                    ResearchJobStep.status.in_(running_statuses)
                )
            )
        )
        return list(result.scalars().all())

    async def mark_started(
        self, step_id: UUID, provider: str = None, model: str = None
    ) -> Optional[ResearchJobStep]:
        """Mark step as started."""
        from datetime import datetime
        updates = {
            "status": JobStatus.EXECUTING,
            "started_at": datetime.utcnow(),
        }
        if provider:
            updates["provider"] = provider
        if model:
            updates["model"] = model
        return await self.update(step_id, **updates)

    async def mark_completed(
        self,
        step_id: UUID,
        output_data: Dict[str, Any],
        cost: float = 0.0,
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> Optional[ResearchJobStep]:
        """Mark step as completed."""
        from datetime import datetime
        step = await self.get_by_id(step_id)
        duration = None
        if step and step.started_at:
            duration = (datetime.utcnow() - step.started_at).total_seconds()

        return await self.update(
            step_id,
            status=JobStatus.COMPLETED,
            output_data=output_data,
            completed_at=datetime.utcnow(),
            duration_seconds=duration,
            cost_usd=cost,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )

    async def mark_failed(
        self, step_id: UUID, error: str
    ) -> Optional[ResearchJobStep]:
        """Mark step as failed."""
        from datetime import datetime
        return await self.update(
            step_id,
            status=JobStatus.FAILED,
            error_message=error,
            completed_at=datetime.utcnow(),
        )

    async def increment_retry(self, step_id: UUID) -> Optional[ResearchJobStep]:
        """Increment retry count and reset status."""
        step = await self.get_by_id(step_id)
        if not step:
            return None
        return await self.update(
            step_id,
            retry_count=step.retry_count + 1,
            status=JobStatus.QUEUED,
            error_message=None,
        )