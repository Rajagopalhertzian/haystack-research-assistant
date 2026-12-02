"""
FastAPI Routes for Research Assistant API.

Endpoints:
- POST /research - Start research (async with job ID)
- GET /research/{job_id} - Get research status/result
- GET /research/{job_id}/stream - SSE stream for progress
- POST /feedback - Submit feedback on research
- GET /sources - Search sources
- GET /health - Health check
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from haystack_research.agents.multi_agent import ResearchOrchestrator, ResearchState
from haystack_research.storage.repositories.job import ResearchJobRepository as JobRepository
from haystack_research.storage.repositories.feedback import FeedbackRepository
from haystack_research.storage.database import get_session_factory
from haystack_research.storage.models.job import JobStatus, ResearchDepth
from haystack_research.llm.router import get_llm_router, LLMRouter
from haystack_research.pipelines.components.retrievers import HybridRetriever

logger = logging.getLogger(__name__)

router = APIRouter(tags=["research"])


# Request/Response Models
class ResearchRequest(BaseModel):
    """Request to start research."""
    question: str = Field(..., min_length=10, max_length=2000, description="Research question")
    context: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional context")
    sources: Optional[List[str]] = Field(default=None, description="Source filters: arxiv, pubmed, patents, web")
    max_sources: int = Field(default=50, ge=1, le=200, description="Maximum sources to retrieve")
    depth: str = Field(default="standard", pattern="^(quick|standard|deep)$", description="Research depth")
    stream: bool = Field(default=False, description="Stream progress via SSE")


class ResearchResponse(BaseModel):
    """Response for research initiation."""
    job_id: str
    status: str
    message: str
    estimated_time_seconds: int


class ResearchStatus(BaseModel):
    """Research job status."""
    job_id: str
    status: str  # pending, running, completed, failed
    progress: float  # 0-1
    current_step: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    completed_at: Optional[datetime] = None


class FeedbackRequest(BaseModel):
    """Feedback on research result."""
    job_id: str
    rating: int = Field(..., ge=1, le=5, description="Overall rating 1-5")
    citation_accuracy: Optional[int] = Field(None, ge=1, le=5)
    completeness: Optional[int] = Field(None, ge=1, le=5)
    clarity: Optional[int] = Field(None, ge=1, le=5)
    usefulness: Optional[int] = Field(None, ge=1, le=5)
    comments: Optional[str] = Field(None, max_length=2000)
    specific_issues: Optional[List[str]] = None


class FeedbackResponse(BaseModel):
    """Feedback submission response."""
    feedback_id: str
    message: str


class SourceSearchRequest(BaseModel):
    """Search sources."""
    query: str = Field(..., min_length=3, max_length=500)
    sources: Optional[List[str]] = None
    limit: int = Field(default=20, ge=1, le=100)
    filters: Optional[Dict[str, Any]] = None


class SourceResult(BaseModel):
    """Search result."""
    id: str
    title: str
    source: str
    authors: List[str]
    year: Optional[int]
    abstract: str
    url: Optional[str]
    relevance_score: float


# Dependency injection
async def get_orchestrator() -> ResearchOrchestrator:
    """Get research orchestrator instance."""
    llm_router = get_llm_router()
    # In production, inject retriever from app state
    return ResearchOrchestrator(router=llm_router)


async def get_job_repo() -> JobRepository:
    """Get job repository."""
    session_factory = get_session_factory()
    async with session_factory() as session:
        return JobRepository(session)


async def get_feedback_repo() -> FeedbackRepository:
    """Get feedback repository."""
    session_factory = get_session_factory()
    async with session_factory() as session:
        return FeedbackRepository(session)


# In-memory job store (replace with Redis in production)
_job_store: Dict[str, ResearchState] = {}


@router.post("/research", response_model=ResearchResponse)
async def start_research(
    request: ResearchRequest,
    background_tasks: BackgroundTasks,
    orchestrator: ResearchOrchestrator = Depends(get_orchestrator),
    job_repo: JobRepository = Depends(get_job_repo),
):
    """Start a new research job."""
    from uuid import UUID
    job_id = str(uuid.uuid4())

    # Create job record - map request fields to model fields
    job_data = {
        "id": UUID(job_id),
        "query": request.question,  # model uses 'query' not 'question'
        "domain": request.context.get("domain") if request.context else None,
        "depth": ResearchDepth(request.depth) if request.depth else ResearchDepth.STANDARD,
        "sources": request.sources or [],
        "max_papers": request.max_sources,
        "status": JobStatus.QUEUED,  # use enum
        "progress": 0,
    }
    await job_repo.create(**job_data)

    # Start background research
    background_tasks.add_task(
        _run_research_background,
        job_id=job_id,
        question=request.question,
        context=request.context,
        orchestrator=orchestrator,
        job_repo=job_repo,
    )

    # Estimate time based on depth
    time_estimates = {"quick": 30, "standard": 120, "deep": 300}

    return ResearchResponse(
        job_id=job_id,
        status="pending",
        message="Research started. Use GET /research/{job_id} to check status or GET /research/{job_id}/stream for live updates.",
        estimated_time_seconds=time_estimates.get(request.depth, 120),
    )


async def _run_research_background(
    job_id: str,
    question: str,
    context: Dict[str, Any],
    orchestrator: ResearchOrchestrator,
    job_repo: JobRepository,
):
    """Background task to run research."""
    from uuid import UUID
    job_uuid = UUID(job_id)
    try:
        # Mark job as started
        await job_repo.mark_started(job_uuid)

        # Run research (for now without progress callback)
        result = await orchestrator.research(question, context, thread_id=job_id)

        # Store result
        await job_repo.mark_completed(
            job_uuid,
            result={
                "report": result.get("final_report"),
                "citations": result.get("citations"),
                "quality_score": result.get("quality_score"),
                "metadata": result.get("metadata"),
            },
        )

    except Exception as e:
        logger.error(f"Research job {job_id} failed: {e}")
        await job_repo.mark_failed(job_uuid, str(e))


@router.get("/research/{job_id}", response_model=ResearchStatus)
async def get_research_status(
    job_id: str,
    job_repo: JobRepository = Depends(get_job_repo),
):
    """Get research job status."""
    from uuid import UUID
    job = await job_repo.get_by_id(UUID(job_id))
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    return ResearchStatus(
        job_id=str(job.id),
        status=job.status.value if hasattr(job.status, 'value') else str(job.status),
        progress=job.progress / 100.0,  # Convert to 0-1 float
        current_step=job.current_step,
        result=job.result,
        error=job.error_message,
        created_at=job.created_at,
        updated_at=job.updated_at,
        completed_at=job.completed_at,
    )


@router.get("/research/{job_id}/stream")
async def stream_research_progress(
    job_id: str,
    job_repo: JobRepository = Depends(get_job_repo),
):
    """Stream research progress via Server-Sent Events."""
    from uuid import UUID
    job_uuid = UUID(job_id)

    async def event_generator() -> AsyncGenerator[str, None]:
        last_progress = -1
        last_status = ""

        while True:
            job = await job_repo.get_by_id(job_uuid)
            if not job:
                yield f"data: {json.dumps({'error': 'Job not found'})}\n\n"
                break

            # Convert status to string
            status_str = job.status.value if hasattr(job.status, 'value') else str(job.status)
            progress_float = job.progress / 100.0

            # Send update if changed
            if progress_float != last_progress or status_str != last_status:
                data = {
                    "job_id": str(job.id),
                    "status": status_str,
                    "progress": progress_float,
                    "current_step": job.current_step,
                    "timestamp": job.updated_at.isoformat(),
                }
                yield f"data: {json.dumps(data)}\n\n"
                last_progress = progress_float
                last_status = status_str

            # Check if done
            if status_str in ("completed", "failed"):
                if job.result:
                    yield f"data: {json.dumps({'result': job.result})}\n\n"
                if job.error_message:
                    yield f"data: {json.dumps({'error': job.error_message})}\n\n"
                break

            await asyncio.sleep(1)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    request: FeedbackRequest,
    feedback_repo: FeedbackRepository = Depends(get_feedback_repo),
    job_repo: JobRepository = Depends(get_job_repo),
):
    """Submit feedback on research result."""
    from haystack_research.storage.models.job import JobStatus
    # Verify job exists
    job = await job_repo.get_by_id(request.job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # Compare status properly (handle both enum and string)
    status_value = job.status.value if hasattr(job.status, 'value') else job.status
    if status_value != "completed":
        raise HTTPException(status_code=400, detail="Can only feedback on completed jobs")

    # Create feedback
    feedback_data = {
        "job_id": request.job_id,
        "rating": request.rating,
        "citation_accuracy": request.citation_accuracy,
        "completeness": request.completeness,
        "clarity": request.clarity,
        "usefulness": request.usefulness,
        "comments": request.comments,
        "specific_issues": request.specific_issues or [],
    }

    feedback = await feedback_repo.create(**feedback_data)

    return FeedbackResponse(
        feedback_id=feedback.id,
        message="Feedback submitted successfully. Thank you!",
    )


@router.get("/sources/search", response_model=List[SourceResult])
async def search_sources(
    query: str = Query(..., min_length=3, max_length=500),
    sources: Optional[str] = Query(None, description="Comma-separated: arxiv,pubmed,patents,web"),
    limit: int = Query(20, ge=1, le=100),
    year_from: Optional[int] = Query(None, ge=1900, le=2100),
    year_to: Optional[int] = Query(None, ge=1900, le=2100),
):
    """Search academic sources."""
    # This would use the hybrid retriever
    # For now, return mock results
    source_list = sources.split(",") if sources else ["arxiv", "pubmed", "patents", "web"]

    # Mock results
    results = []
    for i, src in enumerate(source_list):
        results.append(SourceResult(
            id=f"mock_{src}_{i}",
            title=f"Sample {src.title()} Paper {i+1}: {query}",
            source=src,
            authors=["Author One", "Author Two"],
            year=2024,
            abstract=f"This is a sample abstract for a {src} paper about {query}...",
            url=f"https://{src}.org/paper/mock_{i}",
            relevance_score=0.9 - i * 0.1,
        ))

    return results[:limit]


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "version": "1.0.0",
        "components": {
            "api": "healthy",
            "llm_router": "healthy",
            "database": "healthy",
            "vector_store": "healthy",
        },
    }


@router.get("/metrics")
async def get_metrics():
    """Prometheus metrics endpoint."""
    # This would return Prometheus metrics
    # For now, return basic stats
    llm_router = get_llm_router()
    stats = llm_router.get_stats()

    return {
        "llm_router": stats,
        "jobs": {
            "total": len(_job_store),
            "by_status": {},
        },
    }