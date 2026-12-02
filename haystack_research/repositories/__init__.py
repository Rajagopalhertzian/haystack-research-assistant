"""
Repository layer for Haystack Research Assistant.
"""

from haystack_research.repositories.base import BaseRepository
from haystack_research.repositories.paper_repository import PaperRepository
from haystack_research.repositories.job_repository import JobRepository
from haystack_research.repositories.feedback_repository import FeedbackRepository

__all__ = [
    "BaseRepository",
    "PaperRepository",
    "JobRepository",
    "FeedbackRepository",
]