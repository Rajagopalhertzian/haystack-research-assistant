"""
Workers Package.
"""
from haystack_research.workers.ingestion_worker import (
    celery_app,
    enqueue_arxiv_ingestion,
    enqueue_arxiv_batch,
    enqueue_pubmed_ingestion,
    enqueue_patent_ingestion,
    enqueue_web_ingestion,
    enqueue_local_pdf_ingestion,
)

__all__ = [
    "celery_app",
    "enqueue_arxiv_ingestion",
    "enqueue_arxiv_batch",
    "enqueue_pubmed_ingestion",
    "enqueue_patent_ingestion",
    "enqueue_web_ingestion",
    "enqueue_local_pdf_ingestion",
]