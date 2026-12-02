"""
Repository layer for data access.
"""

from haystack_research.storage.repositories.base import BaseRepository
from haystack_research.storage.repositories.paper import PaperRepository, PaperChunkRepository, PaperTableRepository, PaperFigureRepository
from haystack_research.storage.repositories.job import ResearchJobRepository, ResearchJobStepRepository
from haystack_research.storage.repositories.feedback import FeedbackRepository

__all__ = [
    "BaseRepository",
    "PaperRepository",
    "PaperChunkRepository",
    "PaperTableRepository",
    "PaperFigureRepository",
    "ResearchJobRepository",
    "ResearchJobStepRepository",
    "FeedbackRepository",
]