"""
Haystack Research Assistant - Multi-Agent Academic Research Platform.

A production-grade agentic RAG system for academic literature research
using Haystack 2.x, LangGraph, and multi-provider LLM routing.
"""

__version__ = "0.1.0"
__author__ = "Raja Gopal"
__email__ = "rajagopal@example.com"
__description__ = "Multi-Agent Academic Research Assistant with Haystack 2.x"
__url__ = "https://github.com/Rajagopalhertzian/haystack-research-assistant"

# Main exports
from haystack_research.config import Settings, get_settings, reload_settings
from haystack_research.main import app

__all__ = [
    "Settings",
    "get_settings",
    "reload_settings",
    "app",
    "__version__",
]