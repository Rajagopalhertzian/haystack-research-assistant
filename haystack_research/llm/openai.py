"""
OpenAI LLM Provider.

Supports OpenAI and Azure OpenAI.
"""

from __future__ import annotations

import os
from typing import Any, AsyncIterator, Dict, List, Optional

from openai import AsyncOpenAI

from haystack_research.llm.base import (
    BaseLLMProvider, LLMMessage, LLMResponse, ProviderConfig, ProviderType
)


class OpenAIProvider(BaseLLMProvider):
    """OpenAI LLM provider with Azure support."""

    # OpenAI model pricing (per 1K tokens) - as of 2024
    MODEL_PRICING = {
        "gpt-4o-2024-08-06": {"in": 0.0025, "out": 0.010},
        "gpt-4o-2024-05-13": {"in": 0.005, "out": 0.015},
        "gpt-4o-mini-2024-07-18": {"in": 0.00015, "out": 0.0006},
        "gpt-4-turbo-2024-04-09": {"in": 0.01, "out": 0.03},
        "gpt-3.5-turbo-0125": {"in": 0.0005, "out": 0.0015},
    }

    @property
    def provider_type(self) -> ProviderType:
        return ProviderType.OPENAI

    async def initialize(self) -> None:
        """Initialize OpenAI client."""
        api_key = self.config.api_key or os.getenv(self.config.api_key_env or "OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key not provided")

        kwargs = {"api_key": api_key, "timeout": self.config.timeout}

        # Azure OpenAI support
        if self.config.azure_endpoint:
            kwargs["azure_endpoint"] = self.config.azure_endpoint
            kwargs["azure_deployment"] = self.config.azure_deployment
            kwargs["api_version"] = self.config.api_version or "2024-02-15-preview"

        self._client = AsyncOpenAI(**kwargs)

    async def close(self) -> None:
        """Close OpenAI client."""
        if self._client:
            await self._client.close()

    async def chat(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> LLMResponse:
        """Send chat completion to OpenAI."""
        response = await self._client.chat.completions.create(
            model=self.config.model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=temperature or self.config.temperature,
            max_tokens=max_tokens or self.config.max_tokens,
            stream=False,
        )

        choice = response.choices[0]
        usage = {
            "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
            "completion_tokens": response.usage.completion_tokens if response.usage else 0,
            "total_tokens": response.usage.total_tokens if response.usage else 0,
        }

        # Update pricing
        pricing = self.MODEL_PRICING.get(self.config.model, {})
        if pricing:
            self.config.cost_per_1k_in = pricing.get("in", self.config.cost_per_1k_in)
            self.config.cost_per_1k_out = pricing.get("out", self.config.cost_per_1k_out)

        return LLMResponse(
            content=choice.message.content or "",
            model=self.config.model,
            provider=self.provider_type,
            usage=usage,
            cost_usd=self.calculate_cost(usage),
            finish_reason=choice.finish_reason,
            metadata={"model": self.config.model},
        )

    async def stream_chat(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        """Stream chat from OpenAI."""
        stream = await self._client.chat.completions.create(
            model=self.config.model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=temperature or self.config.temperature,
            max_tokens=max_tokens or self.config.max_tokens,
            stream=True,
        )

        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def structured_output(
        self,
        messages: List[LLMMessage],
        schema: Dict[str, Any],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Get structured output from OpenAI using JSON Schema."""
        import json

        response = await self._client.chat.completions.create(
            model=self.config.model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=temperature or 0.0,
            max_tokens=max_tokens or self.config.max_tokens,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "schema": schema,
                    "strict": True,
                },
            },
        )

        content = response.choices[0].message.content or "{}"
        return json.loads(content)