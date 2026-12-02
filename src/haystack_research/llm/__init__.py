"""
LLM Provider layer with multi-provider routing.

Supports: Local (Ollama), Groq, OpenAI, Anthropic
"""

from haystack_research.llm.base import BaseLLMProvider, LLMMessage, LLMResponse, ProviderType
from haystack_research.llm.router import LLMRouter, get_llm_router
from haystack_research.llm.local import OllamaProvider
from haystack_research.llm.groq import GroqProvider
from haystack_research.llm.openai import OpenAIProvider
from haystack_research.llm.anthropic import AnthropicProvider

__all__ = [
    "BaseLLMProvider",
    "LLMMessage",
    "LLMResponse",
    "ProviderType",
    "LLMRouter",
    "get_llm_router",
    "OllamaProvider",
    "GroqProvider",
    "OpenAIProvider",
    "AnthropicProvider",
]