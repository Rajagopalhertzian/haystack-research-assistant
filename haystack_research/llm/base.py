"""
Base LLM Provider classes and types.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Dict, List, Optional, Union

from pydantic import BaseModel, Field


class ProviderType(str, Enum):
    """Supported LLM provider types."""
    LOCAL = "local"
    GROQ = "groq"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


class LLMMessage(BaseModel):
    """Message in a conversation."""
    role: str  # system, user, assistant, tool
    content: str
    name: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None


class LLMResponse(BaseModel):
    """LLM response."""
    content: str
    model: str
    provider: ProviderType
    usage: Dict[str, int] = Field(default_factory=dict)  # prompt_tokens, completion_tokens, total_tokens
    cost_usd: float = 0.0
    finish_reason: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ProviderConfig(BaseModel):
    """Provider configuration."""
    type: ProviderType
    model: str
    enabled: bool = True
    max_tokens: int = 8192
    temperature: float = 0.1
    timeout: int = 60
    supports_structured_output: bool = True
    supports_streaming: bool = True
    cost_per_1k_in: float = 0.0
    cost_per_1k_out: float = 0.0

    # Provider-specific
    base_url: str = ""
    api_key_env: str = ""
    api_key: str = ""
    # Azure OpenAI
    azure_endpoint: str = ""
    azure_deployment: str = ""
    api_version: str = ""


class BaseLLMProvider(ABC):
    """Abstract base class for LLM providers."""

    def __init__(self, config: ProviderConfig):
        self.config = config
        self._client = None

    @property
    @abstractmethod
    def provider_type(self) -> ProviderType:
        """Return provider type."""
        pass

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the provider client."""
        pass

    @abstractmethod
    async def close(self) -> None:
        """Close the provider client."""
        pass

    @abstractmethod
    async def chat(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> LLMResponse:
        """Send chat completion request."""
        pass

    @abstractmethod
    async def stream_chat(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        """Stream chat completion."""
        pass

    @abstractmethod
    async def structured_output(
        self,
        messages: List[LLMMessage],
        schema: Dict[str, Any],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Get structured output matching JSON schema."""
        pass

    def calculate_cost(self, usage: Dict[str, int]) -> float:
        """Calculate cost from token usage."""
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        cost = (
            (prompt_tokens / 1000) * self.config.cost_per_1k_in +
            (completion_tokens / 1000) * self.config.cost_per_1k_out
        )
        return cost

    async def health_check(self) -> bool:
        """Check if provider is healthy."""
        try:
            response = await self.chat([
                LLMMessage(role="user", content="ping")
            ], max_tokens=5)
            return bool(response.content)
        except Exception:
            return False


class ProviderRegistry:
    """Registry for LLM providers."""

    def __init__(self):
        self._providers: Dict[str, BaseLLMProvider] = {}
        self._configs: Dict[str, ProviderConfig] = {}

    def register(self, name: str, provider: BaseLLMProvider, config: ProviderConfig) -> None:
        """Register a provider."""
        self._providers[name] = provider
        self._configs[name] = config

    def get(self, name: str) -> Optional[BaseLLMProvider]:
        """Get provider by name."""
        return self._providers.get(name)

    def get_config(self, name: str) -> Optional[ProviderConfig]:
        """Get provider config."""
        return self._configs.get(name)

    def list_providers(self) -> List[str]:
        """List registered provider names."""
        return list(self._providers.keys())

    def list_enabled(self) -> List[str]:
        """List enabled provider names."""
        return [
            name for name, config in self._configs.items()
            if config.enabled and name in self._providers
        ]


# Global registry
_provider_registry = ProviderRegistry()


def get_provider_registry() -> ProviderRegistry:
    """Get global provider registry."""
    return _provider_registry