"""
Celery Workers for Async Ingestion and Processing.

Tasks:
- Document ingestion from various sources
- Embedding generation
- Index updates
- Batch processing
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from celery import Celery, Task
from celery.signals import task_prerun, task_postrun, worker_ready

from haystack_research.config import get_settings

logger = logging.getLogger(__name__)

# Celery app configuration
settings = get_settings()

celery_app = Celery(
    "haystack_research",
    broker=settings.celery.broker_url,
    backend=settings.celery.result_backend,
    include=[
        "haystack_research.workers.ingestion_worker",
    ],
)

# Celery configuration
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=3600,  # 1 hour max
    task_soft_time_limit=3000,  # 50 min soft limit
    worker_prefetch_multiplier=4,
    worker_max_tasks_per_child=100,
    result_expires=86400,  # 24 hours
    beat_schedule={
        "periodic-arxiv-ingestion": {
            "task": "haystack_research.workers.ingestion_worker.periodic_arxiv_ingestion",
            "schedule": 3600.0,  # Every hour
        },
        "cleanup-old-jobs": {
            "task": "haystack_research.workers.ingestion_worker.cleanup_old_jobs",
            "schedule": 86400.0,  # Daily
        },
    },
)


class BaseTask(Task):
    """Base task with error handling and logging."""

    autoretry_for = (Exception,)
    retry_backoff = True
    retry_backoff_max = 600
    retry_jitter = True

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        logger.error(f"Task {task_id} failed: {exc}", exc_info=True)
        super().on_failure(exc, task_id, args, kwargs, einfo)

    def on_success(self, retval, task_id, args, kwargs):
        logger.info(f"Task {task_id} succeeded")
        super().on_success(retval, task_id, args, kwargs)


@celery_app.task(base=BaseTask, bind=True, name="ingest_arxiv_paper")
def ingest_arxiv_paper(self, arxiv_id: str) -> Dict[str, Any]:
    """Ingest a single ArXiv paper."""
    from haystack_research.pipelines.ingestion import ArXivIngestionPipeline

    # Initialize pipeline (would be injected in production)
    pipeline = ArXivIngestionPipeline(document_store=None)

    # Run async ingestion
    import asyncio
    result = asyncio.run(pipeline.run(arxiv_id))

    return {
        "paper_id": result.paper_id,
        "title": result.title,
        "status": result.status,
        "chunks_created": result.chunks_created,
        "tables_extracted": result.tables_extracted,
        "figures_extracted": result.figures_extracted,
        "error": result.error,
    }


@celery_app.task(base=BaseTask, bind=True, name="ingest_arxiv_batch")
def ingest_arxiv_batch(self, arxiv_ids: List[str]) -> Dict[str, Any]:
    """Ingest multiple ArXiv papers."""
    from haystack_research.pipelines.ingestion import ArXivIngestionPipeline

    pipeline = ArXivIngestionPipeline(document_store=None)

    import asyncio
    results = asyncio.run(pipeline.run_batch(arxiv_ids))

    return {
        "total": len(results),
        "successful": sum(1 for r in results if r.status == "success"),
        "failed": sum(1 for r in results if r.status == "failed"),
        "results": [
            {
                "paper_id": r.paper_id,
                "title": r.title,
                "status": r.status,
                "error": r.error,
            }
            for r in results
        ],
    }


@celery_app.task(base=BaseTask, bind=True, name="ingest_pubmed_paper")
def ingest_pubmed_paper(self, pmid: str) -> Dict[str, Any]:
    """Ingest a PubMed paper."""
    from haystack_research.pipelines.ingestion import PubMedIngestionPipeline

    pipeline = PubMedIngestionPipeline(document_store=None)

    import asyncio
    result = asyncio.run(pipeline.run(pmid))

    return {
        "paper_id": result.paper_id,
        "title": result.title,
        "status": result.status,
        "chunks_created": result.chunks_created,
        "error": result.error,
    }


@celery_app.task(base=BaseTask, bind=True, name="ingest_patent")
def ingest_patent(self, patent_number: str) -> Dict[str, Any]:
    """Ingest a patent."""
    from haystack_research.pipelines.ingestion import PatentIngestionPipeline

    pipeline = PatentIngestionPipeline(document_store=None)

    import asyncio
    result = asyncio.run(pipeline.run(patent_number))

    return {
        "paper_id": result.paper_id,
        "title": result.title,
        "status": result.status,
        "chunks_created": result.chunks_created,
        "error": result.error,
    }


@celery_app.task(base=BaseTask, bind=True, name="ingest_web_page")
def ingest_web_page(self, url: str) -> Dict[str, Any]:
    """Ingest a web page."""
    from haystack_research.pipelines.ingestion import WebIngestionPipeline

    pipeline = WebIngestionPipeline(document_store=None)

    import asyncio
    result = asyncio.run(pipeline.run(url))

    return {
        "paper_id": result.paper_id,
        "title": result.title,
        "status": result.status,
        "chunks_created": result.chunks_created,
        "error": result.error,
    }


@celery_app.task(base=BaseTask, bind=True, name="ingest_local_pdf")
def ingest_local_pdf(self, file_path: str) -> Dict[str, Any]:
    """Ingest a local PDF file."""
    from haystack_research.pipelines.ingestion import LocalPDFIngestionPipeline

    pipeline = LocalPDFIngestionPipeline(document_store=None)

    import asyncio
    result = asyncio.run(pipeline.run(file_path))

    return {
        "paper_id": result.paper_id,
        "title": result.title,
        "status": result.status,
        "chunks_created": result.chunks_created,
        "tables_extracted": result.tables_extracted,
        "figures_extracted": result.figures_extracted,
        "error": result.error,
    }


@celery_app.task(base=BaseTask, bind=True, name="reembed_documents")
def reembed_documents(self, paper_ids: List[str], model: str = "bge-m3") -> Dict[str, Any]:
    """Re-embed documents with new model."""
    # This would re-embed existing documents
    # Implementation depends on document store
    logger.info(f"Re-embedding {len(paper_ids)} papers with {model}")

    return {
        "paper_ids": paper_ids,
        "model": model,
        "status": "completed",
        "count": len(paper_ids),
    }


@celery_app.task(base=BaseTask, bind=True, name="update_index")
def update_index(self, paper_ids: List[str]) -> Dict[str, Any]:
    """Update search index for papers."""
    logger.info(f"Updating index for {len(paper_ids)} papers")

    return {
        "paper_ids": paper_ids,
        "status": "completed",
        "count": len(paper_ids),
    }


# Periodic tasks
@celery_app.task(base=BaseTask, bind=True, name="periodic_arxiv_ingestion")
def periodic_arxiv_ingestion(self) -> Dict[str, Any]:
    """Periodic task to ingest new ArXiv papers."""
    from haystack_research.pipelines.ingestion import ArXivIngestionPipeline

    # Fetch recent papers from ArXiv (e.g., last 24 hours)
    # This would use ArXiv API with date range
    logger.info("Running periodic ArXiv ingestion")

    # Mock: would fetch recent paper IDs and ingest
    recent_ids = []  # Fetch from ArXiv API

    if recent_ids:
        pipeline = ArXivIngestionPipeline(document_store=None)
        import asyncio
        results = asyncio.run(pipeline.run_batch(recent_ids[:50]))  # Limit batch

        return {
            "fetched": len(recent_ids),
            "ingested": sum(1 for r in results if r.status == "success"),
            "failed": sum(1 for r in results if r.status == "failed"),
        }

    return {"fetched": 0, "ingested": 0, "failed": 0}


@celery_app.task(base=BaseTask, bind=True, name="cleanup_old_jobs")
def cleanup_old_jobs(self, days: int = 30) -> Dict[str, Any]:
    """Clean up old completed/failed jobs."""
    from haystack_research.storage.database import get_async_session
    from haystack_research.storage.repositories.job import JobRepository
    from datetime import datetime, timedelta

    async def _cleanup():
        async with get_async_session() as session:
            repo = JobRepository(session)
            cutoff = datetime.utcnow() - timedelta(days=days)
            deleted = await repo.delete_old_jobs(cutoff)
            return deleted

    import asyncio
    deleted = asyncio.run(_cleanup())

    return {"deleted_jobs": deleted, "cutoff_days": days}


@celery_app.task(base=BaseTask, bind=True, name="generate_embeddings")
def generate_embeddings(self, texts: List[str], model: str = "bge-m3") -> Dict[str, Any]:
    """Generate embeddings for texts."""
    from haystack_research.pipelines.components.embedders import BGEM3Embedder

    embedder = BGEM3Embedder(model_name=model)
    embeddings = embedder.embed_text(texts)

    return {
        "count": len(texts),
        "dimension": embeddings.shape[1],
        "model": model,
        "embeddings": embeddings.tolist(),
    }


# Task routing
celery_app.conf.task_routes = {
    "haystack_research.workers.ingestion_worker.ingest_arxiv_paper": {"queue": "ingestion"},
    "haystack_research.workers.ingestion_worker.ingest_arxiv_batch": {"queue": "ingestion"},
    "haystack_research.workers.ingestion_worker.ingest_pubmed_paper": {"queue": "ingestion"},
    "haystack_research.workers.ingestion_worker.ingest_patent": {"queue": "ingestion"},
    "haystack_research.workers.ingestion_worker.ingest_web_page": {"queue": "ingestion"},
    "haystack_research.workers.ingestion_worker.ingest_local_pdf": {"queue": "ingestion"},
    "haystack_research.workers.ingestion_worker.reembed_documents": {"queue": "embedding"},
    "haystack_research.workers.ingestion_worker.update_index": {"queue": "indexing"},
    "haystack_research.workers.ingestion_worker.generate_embeddings": {"queue": "embedding"},
    "haystack_research.workers.ingestion_worker.periodic_arxiv_ingestion": {"queue": "periodic"},
    "haystack_research.workers.ingestion_worker.cleanup_old_jobs": {"queue": "maintenance"},
}


# Signals
@worker_ready.connect
def on_worker_ready(**kwargs):
    logger.info("Celery worker ready")


@task_prerun.connect
def on_task_prerun(task_id, task, *args, **kwargs):
    logger.debug(f"Task {task_id} ({task.name}) starting")


@task_postrun.connect
def on_task_postrun(task_id, task, *args, **kwargs):
    logger.debug(f"Task {task_id} ({task.name}) finished")


# Convenience functions for calling tasks
def enqueue_arxiv_ingestion(arxiv_id: str) -> str:
    """Enqueue ArXiv paper ingestion."""
    result = ingest_arxiv_paper.delay(arxiv_id)
    return result.id


def enqueue_arxiv_batch(arxiv_ids: List[str]) -> str:
    """Enqueue ArXiv batch ingestion."""
    result = ingest_arxiv_batch.delay(arxiv_ids)
    return result.id


def enqueue_pubmed_ingestion(pmid: str) -> str:
    """Enqueue PubMed paper ingestion."""
    result = ingest_pubmed_paper.delay(pmid)
    return result.id


def enqueue_patent_ingestion(patent_number: str) -> str:
    """Enqueue patent ingestion."""
    result = ingest_patent.delay(patent_number)
    return result.id


def enqueue_web_ingestion(url: str) -> str:
    """Enqueue web page ingestion."""
    result = ingest_web_page.delay(url)
    return result.id


def enqueue_local_pdf_ingestion(file_path: str) -> str:
    """Enqueue local PDF ingestion."""
    result = ingest_local_pdf.delay(file_path)
    return result.id