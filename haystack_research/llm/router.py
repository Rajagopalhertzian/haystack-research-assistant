"""
LLM Router with Task Classification and Fallback Chains.

Routes requests to optimal provider based on:
- Task type (planning, extraction, reasoning, summarization, etc.)
- Cost optimization (local-first strategy)
- Provider health and availability
- Performance requirements
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Dict, List, Optional, Type

from haystack_research.llm.base import (
    BaseLLMProvider, LLMMessage, LLMResponse, ProviderConfig, ProviderType, get_provider_registry
)
from haystack_research.llm.local import OllamaProvider
from haystack_research.llm.groq import GroqProvider
from haystack_research.llm.openai import OpenAIProvider
from haystack_research.llm.anthropic import AnthropicProvider

logger = logging.getLogger(__name__)


class TaskType(str, Enum):
    """Task types for routing."""
    PLANNING = "planning"           # Complex reasoning, task decomposition
    EXTRACTION = "extraction"       # Structured data extraction
    REASONING = "reasoning"         # Multi-step logical reasoning
    SUMMARIZATION = "summarization" # Long-form summarization
    QUESTION_ANSWERING = "qa"       # General Q&A
    CODE_GENERATION = "code"        # Code generation
    CRITIQUE = "critique"           # Evaluation, criticism
    REPORT_GENERATION = "report"    # Report writing
    SIMPLE_CHAT = "chat"            # Simple conversation


@dataclass
class RoutingRule:
    """Routing rule for a task type."""
    task_type: TaskType
    preferred_providers: List[ProviderType]  # Ordered by preference
    requires_structured_output: bool = False
    requires_streaming: bool = False
    max_cost_per_1k: Optional[float] = None  # Max acceptable cost per 1K tokens
    min_context_window: int = 4096


@dataclass
class RouterConfig:
    """Router configuration."""
    # Task routing rules
    routing_rules: List[RoutingRule] = field(default_factory=list)

    # Fallback chain (used when preferred unavailable)
    fallback_chain: List[ProviderType] = field(
        default_factory=lambda: [
            ProviderType.LOCAL,  # Free, private
            ProviderType.GROQ,   # Fast, cheap
            ProviderType.OPENAI, # Reliable
            ProviderType.ANTHROPIC,  # High quality
        ]
    )

    # Cost optimization
    prefer_local: bool = True
    max_cost_ratio: float = 10.0  # Max cost ratio vs local (for non-critical tasks)

    # Health checking
    health_check_interval: int = 60  # seconds
    enable_health_checks: bool = True

    # Performance
    timeout: int = 60
    max_retries: int = 2


class TaskClassifier:
    """Classifies tasks to determine routing."""

    # Keywords for each task type
    TASK_KEYWORDS = {
        TaskType.PLANNING: [
            "plan", "decompose", "break down", "steps", "strategy", "approach",
            "roadmap", "design", "architecture", "workflow", "pipeline"
        ],
        TaskType.EXTRACTION: [
            "extract", "parse", "identify", "find", "get", "retrieve",
            "structured", "json", "schema", "fields", "entities"
        ],
        TaskType.REASONING: [
            "reason", "analyze", "evaluate", "compare", "contrast", "deduce",
            "infer", "conclude", "logic", "argument", "evidence", "multi-hop"
        ],
        TaskType.SUMMARIZATION: [
            "summarize", "summary", "tl;dr", "condense", "brief", "overview",
            "digest", "key points", "highlights"
        ],
        TaskType.QUESTION_ANSWERING: [
            "what", "who", "when", "where", "why", "how", "which",
            "explain", "define", "describe", "tell me"
        ],
        TaskType.CODE_GENERATION: [
            "code", "function", "class", "implement", "write", "script",
            "program", "algorithm", "snippet", "example", "debug"
        ],
        TaskType.CRITIQUE: [
            "critique", "review", "evaluate", "assess", "judge", "score",
            "feedback", "improve", "strengths", "weaknesses", "quality"
        ],
        TaskType.REPORT_GENERATION: [
            "report", "document", "write", "generate", "create", "compose",
            "paper", "article", "essay", "analysis"
        ],
    }

    @classmethod
    def classify(cls, messages: List[LLMMessage], schema: Optional[Dict] = None) -> TaskType:
        """Classify task based on messages and schema."""
        # Combine all user messages
        user_content = " ".join(
            m.content.lower() for m in messages if m.role == "user"
        )

        # If schema provided, likely extraction
        if schema:
            return TaskType.EXTRACTION

        # Score each task type
        scores = {task: 0 for task in TaskType}

        for task_type, keywords in cls.TASK_KEYWORDS.items():
            for keyword in keywords:
                if keyword in user_content:
                    scores[task_type] += 1

        # Return highest scoring task type
        best_task = max(scores, key=scores.get)

        # Default to QA if no clear match
        if scores[best_task] == 0:
            return TaskType.QUESTION_ANSWERING

        return best_task


class LLMRouter:
    """
    Intelligent LLM router with:
    - Task classification
    - Provider selection based on capabilities
    - Cost-aware routing (local-first)
    - Fallback chains
    - Health monitoring
    - Cost tracking
    """

    def __init__(self, config: Optional[RouterConfig] = None):
        self.config = config or RouterConfig()
        self._registry = get_provider_registry()
        self._provider_instances: Dict[str, BaseLLMProvider] = {}
        self._health_status: Dict[str, bool] = {}
        self._last_health_check: Dict[str, float] = {}
        self._total_cost: float = 0.0
        self._request_counts: Dict[str, int] = {}

        # Initialize default routing rules
        self._init_default_rules()

    def _init_default_rules(self) -> None:
        """Initialize default routing rules."""
        self.config.routing_rules = [
            RoutingRule(
                task_type=TaskType.PLANNING,
                preferred_providers=[
                    ProviderType.ANTHROPIC,  # Best reasoning
                    ProviderType.OPENAI,
                    ProviderType.GROQ,
                    ProviderType.LOCAL,
                ],
                min_context_window=8192,
            ),
            RoutingRule(
                task_type=TaskType.REASONING,
                preferred_providers=[
                    ProviderType.ANTHROPIC,
                    ProviderType.OPENAI,
                    ProviderType.GROQ,
                    ProviderType.LOCAL,
                ],
                min_context_window=8192,
            ),
            RoutingRule(
                task_type=TaskType.EXTRACTION,
                preferred_providers=[
                    ProviderType.OPENAI,      # Best JSON Schema support
                    ProviderType.ANTHROPIC,   # Good tool use
                    ProviderType.GROQ,        # JSON mode
                    ProviderType.LOCAL,       # Format parameter
                ],
                requires_structured_output=True,
            ),
            RoutingRule(
                task_type=TaskType.CRITIQUE,
                preferred_providers=[
                    ProviderType.ANTHROPIC,   # Best evaluation
                    ProviderType.OPENAI,
                    ProviderType.LOCAL,
                    ProviderType.GROQ,
                ],
            ),
            RoutingRule(
                task_type=TaskType.SUMMARIZATION,
                preferred_providers=[
                    ProviderType.LOCAL,       # Free, good for long context
                    ProviderType.GROQ,        # Fast, large context
                    ProviderType.OPENAI,
                    ProviderType.ANTHROPIC,
                ],
                min_context_window=16384,
            ),
            RoutingRule(
                task_type=TaskType.REPORT_GENERATION,
                preferred_providers=[
                    ProviderType.ANTHROPIC,   # Best writing
                    ProviderType.OPENAI,
                    ProviderType.LOCAL,
                    ProviderType.GROQ,
                ],
                min_context_window=8192,
            ),
            RoutingRule(
                task_type=TaskType.CODE_GENERATION,
                preferred_providers=[
                    ProviderType.ANTHROPIC,   # Best coding
                    ProviderType.OPENAI,
                    ProviderType.GROQ,
                    ProviderType.LOCAL,
                ],
            ),
            RoutingRule(
                task_type=TaskType.QUESTION_ANSWERING,
                preferred_providers=[
                    ProviderType.LOCAL,       # Free first
                    ProviderType.GROQ,        # Fast, cheap
                    ProviderType.OPENAI,
                    ProviderType.ANTHROPIC,
                ],
            ),
            RoutingRule(
                task_type=TaskType.SIMPLE_CHAT,
                preferred_providers=[
                    ProviderType.LOCAL,       # Free
                    ProviderType.GROQ,        # Fast
                    ProviderType.OPENAI,
                    ProviderType.ANTHROPIC,
                ],
            ),
        ]

    def _get_provider_class(self, provider_type: ProviderType) -> Type[BaseLLMProvider]:
        """Get provider class for type."""
        mapping = {
            ProviderType.LOCAL: OllamaProvider,
            ProviderType.GROQ: GroqProvider,
            ProviderType.OPENAI: OpenAIProvider,
            ProviderType.ANTHROPIC: AnthropicProvider,
        }
        return mapping[provider_type]

    async def _get_or_create_provider(
        self,
        provider_type: ProviderType,
        model: Optional[str] = None
    ) -> Optional[BaseLLMProvider]:
        """Get or create provider instance."""
        # Check registry first
        for name, provider in self._registry._providers.items():
            config = self._registry.get_config(name)
            if config and config.type == provider_type:
                if model is None or config.model == model:
                    return provider

        # Check if we have a cached instance
        key = f"{provider_type.value}:{model or 'default'}"
        if key in self._provider_instances:
            return self._provider_instances[key]

        # Create new provider with default config
        try:
            provider_class = self._get_provider_class(provider_type)
            config = ProviderConfig(
                type=provider_type,
                model=model or self._get_default_model(provider_type),
            )
            provider = provider_class(config)
            await provider.initialize()
            self._provider_instances[key] = provider
            return provider
        except Exception as e:
            logger.warning(f"Failed to create {provider_type} provider: {e}")
            return None

    def _get_default_model(self, provider_type: ProviderType) -> str:
        """Get default model for provider."""
        defaults = {
            ProviderType.LOCAL: "llama3.1:8b",
            ProviderType.GROQ: "llama-3.1-70b-versatile",
            ProviderType.OPENAI: "gpt-4o-mini",
            ProviderType.ANTHROPIC: "claude-3-5-haiku-20241022",
        }
        return defaults[provider_type]

    def _select_provider(
        self,
        task_type: TaskType,
        requires_structured: bool = False,
        requires_streaming: bool = False,
        preferred_model: Optional[str] = None,
    ) -> List[ProviderType]:
        """Select ordered list of providers for task."""
        # Find matching rule
        rule = None
        for r in self.config.routing_rules:
            if r.task_type == task_type:
                rule = r
                break

        if not rule:
            rule = RoutingRule(
                task_type=task_type,
                preferred_providers=self.config.fallback_chain,
            )

        # Start with preferred providers
        candidates = list(rule.preferred_providers)

        # Filter by capabilities
        filtered = []
        for p in candidates:
            provider = self._registry.get(p.value)
            if not provider:
                continue
            config = self._registry.get_config(p.value)
            if not config or not config.enabled:
                continue

            # Check structured output
            if requires_structured and not config.supports_structured_output:
                continue

            # Check streaming
            if requires_streaming and not config.supports_streaming:
                continue

            # Check context window
            if rule.min_context_window > 8192:  # Simplified check
                # In real implementation, check model's actual context window
                pass

            # Check cost
            if rule.max_cost_per_1k:
                avg_cost = (config.cost_per_1k_in + config.cost_per_1k_out) / 2
                if avg_cost > rule.max_cost_per_1k:
                    continue

            filtered.append(p)

        # Apply cost optimization (local-first)
        if self.config.prefer_local and ProviderType.LOCAL in filtered:
            # Move local to front if not already there
            filtered.remove(ProviderType.LOCAL)
            filtered.insert(0, ProviderType.LOCAL)

        # Add fallback chain for any missing
        for p in self.config.fallback_chain:
            if p not in filtered:
                filtered.append(p)

        return filtered

    async def _check_health(self, provider_type: ProviderType) -> bool:
        """Check provider health with caching."""
        key = provider_type.value
        now = time.time()

        # Use cached result if recent
        if key in self._last_health_check:
            if now - self._last_health_check[key] < self.config.health_check_interval:
                return self._health_status.get(key, True)

        # Perform health check
        provider = await self._get_or_create_provider(provider_type)
        if provider:
            healthy = await provider.health_check()
            self._health_status[key] = healthy
            self._last_health_check[key] = now
            return healthy

        return False

    async def route(
        self,
        messages: List[LLMMessage],
        task_type: Optional[TaskType] = None,
        schema: Optional[Dict[str, Any]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        preferred_model: Optional[str] = None,
    ) -> LLMResponse:
        """
        Route request to best available provider.

        Args:
            messages: Conversation messages
            task_type: Explicit task type (auto-classified if not provided)
            schema: JSON schema for structured output
            temperature: Sampling temperature
            max_tokens: Max tokens to generate
            stream: Whether to stream (uses first provider that supports it)
            preferred_model: Specific model to use

        Returns:
            LLMResponse from selected provider
        """
        # Classify task if not provided
        if task_type is None:
            task_type = TaskClassifier.classify(messages, schema)

        requires_structured = schema is not None

        # Select providers
        providers = self._select_provider(
            task_type=task_type,
            requires_structured=requires_structured,
            requires_streaming=stream,
            preferred_model=preferred_model,
        )

        last_error = None

        for provider_type in providers:
            # Check health
            if self.config.enable_health_checks:
                healthy = await self._check_health(provider_type)
                if not healthy:
                    logger.info(f"Provider {provider_type} unhealthy, trying next")
                    continue

            # Get provider
            provider = await self._get_or_create_provider(
                provider_type, preferred_model
            )

            if not provider:
                continue

            try:
                # Route based on request type
                if requires_structured:
                    result = await provider.structured_output(
                        messages, schema, temperature, max_tokens
                    )
                    # Convert to LLMResponse
                    response = LLMResponse(
                        content=str(result),
                        model=provider.config.model,
                        provider=provider_type,
                        usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                        cost_usd=0.0,
                        metadata={"structured_output": True, "result": result},
                    )
                elif stream:
                    # For streaming, return a special response
                    # Actual streaming handled by caller
                    response = LLMResponse(
                        content="",
                        model=provider.config.model,
                        provider=provider_type,
                        usage={},
                        cost_usd=0.0,
                        metadata={"stream_provider": provider},
                    )
                else:
                    response = await provider.chat(
                        messages, temperature, max_tokens
                    )

                # Track usage
                self._total_cost += response.cost_usd
                self._request_counts[provider_type.value] = \
                    self._request_counts.get(provider_type.value, 0) + 1

                logger.info(
                    f"Routed {task_type} to {provider_type} "
                    f"(cost: ${response.cost_usd:.6f})"
                )

                return response

            except Exception as e:
                last_error = e
                logger.warning(f"Provider {provider_type} failed: {e}")
                continue

        raise RuntimeError(f"All providers failed. Last error: {last_error}")

    async def stream_route(
        self,
        messages: List[LLMMessage],
        task_type: Optional[TaskType] = None,
        schema: Optional[Dict[str, Any]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        preferred_model: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Stream response from best provider."""
        if task_type is None:
            task_type = TaskClassifier.classify(messages, schema)

        providers = self._select_provider(
            task_type=task_type,
            requires_structured=schema is not None,
            requires_streaming=True,
            preferred_model=preferred_model,
        )

        for provider_type in providers:
            if self.config.enable_health_checks:
                healthy = await self._check_health(provider_type)
                if not healthy:
                    continue

            provider = await self._get_or_create_provider(provider_type, preferred_model)
            if not provider:
                continue

            try:
                async for chunk in provider.stream_chat(messages, temperature, max_tokens):
                    yield chunk

                # Track usage (approximate)
                self._request_counts[provider_type.value] = \
                    self._request_counts.get(provider_type.value, 0) + 1

                return  # Success, don't try other providers

            except Exception as e:
                logger.warning(f"Stream from {provider_type} failed: {e}")
                continue

        raise RuntimeError("All streaming providers failed")

    def get_stats(self) -> Dict[str, Any]:
        """Get routing statistics."""
        return {
            "total_cost_usd": self._total_cost,
            "request_counts": self._request_counts,
            "health_status": self._health_status,
            "enabled_providers": self._registry.list_enabled(),
        }

    async def close(self) -> None:
        """Close all provider connections."""
        for provider in self._provider_instances.values():
            await provider.close()
        self._provider_instances.clear()


# Convenience function for quick routing
async def quick_chat(
    messages: List[LLMMessage],
    task_type: Optional[TaskType] = None,
    **kwargs,
) -> LLMResponse:
    """Quick chat with automatic routing."""
    router = LLMRouter()
    try:
        return await router.route(messages, task_type, **kwargs)
    finally:
        await router.close()


async def quick_stream(
    messages: List[LLMMessage],
    task_type: Optional[TaskType] = None,
    **kwargs,
) -> AsyncIterator[str]:
    """Quick streaming chat with automatic routing."""
    router = LLMRouter()
    try:
        async for chunk in router.stream_route(messages, task_type, **kwargs):
            yield chunk
    finally:
        await router.close()


# Global router instance
_router_instance: Optional[LLMRouter] = None


def get_llm_router(config: Optional[RouterConfig] = None) -> LLMRouter:
    """Get or create global LLM router instance."""
    global _router_instance
    if _router_instance is None:
        _router_instance = LLMRouter(config)
    return _router_instance


def reset_llm_router() -> None:
    """Reset global router instance."""
    global _router_instance
    _router_instance = None