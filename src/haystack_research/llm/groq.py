"""
Groq LLM Provider.

Fast inference for Llama, Mixtral, Gemma models.
"""

from __future__ import annotations

import os
from typing import Any, AsyncIterator, Dict, List, Optional

from groq import AsyncGroq

from haystack_research.llm.base import (
    BaseLLMProvider, LLMMessage, LLMResponse, ProviderConfig, ProviderType
)


class GroqProvider(BaseLLMProvider):
    """Groq LLM provider for fast inference."""

    # Groq model pricing (per 1K tokens) - as of 2024
    MODEL_PRICING = {
        "llama-3.1-70b-versatile": {"in": 0.00059, "out": 0.00079},
        "llama-3.1-8b-instant": {"in": 0.00005, "out": 0.00008},
        "mixtral-8x7b-32768": {"in": 0.00024, "out": 0.00024},
        "gemma2-9b-it": {"in": 0.00007, "out": 0.00007},
        "llama3-70b-8192": {"in": 0.00059, "out": 0.00079},
        "llama3-8b-8192": {"in": 0.00005, "out": 0.00008},
    }

    @property
    def provider_type(self) -> ProviderType:
        return ProviderType.GROQ

    async def initialize(self) -> None:
        """Initialize Groq client."""
        api_key = self.config.api_key or os.getenv(self.config.api_key_env or "GROQ_API_KEY")
        if not api_key:
            raise ValueError("Groq API key not provided")

        self._client = AsyncGroq(
            api_key=api_key,
            timeout=self.config.timeout,
        )

    async def close(self) -> None:
        """Close Groq client."""
        if self._client:
            await self._client.close()

    async def chat(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> LLMResponse:
        """Send chat completion to Groq."""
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

        # Update config pricing if model in pricing table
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
        """Stream chat from Groq."""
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
        """Get structured output from Groq using JSON mode."""
        import json

        # Add schema instruction
        schema_instruction = f"\n\nRespond with valid JSON matching this schema: {json.dumps(schema)}"

        enhanced_messages = list(messages)
        if enhanced_messages and enhanced_messages[0].role == "system":
            enhanced_messages[0] = LLMMessage(
                role="system",
                content=enhanced_messages[0].content + schema_instruction,
            )
        else:
            enhanced_messages.insert(0, LLMMessage(
                role="system",
                content=f"You are a helpful assistant. {schema_instruction}",
            ))

        response = await self._client.chat.completions.create(
            model=self.config.model,
            messages=[{"role": m.role, "content": m.content} for m in enhanced_messages],
            temperature=temperature or 0.0,
            max_tokens=max_tokens or self.config.max_tokens,
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content or "{}"
        return json.loads(content)