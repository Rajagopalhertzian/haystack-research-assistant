"""
Anthropic LLM Provider.

Supports Claude models with high-quality reasoning.
"""

from __future__ import annotations

import os
from typing import Any, AsyncIterator, Dict, List, Optional

from anthropic import AsyncAnthropic

from haystack_research.llm.base import (
    BaseLLMProvider, LLMMessage, LLMResponse, ProviderConfig, ProviderType
)


class AnthropicProvider(BaseLLMProvider):
    """Anthropic LLM provider for Claude models."""

    # Anthropic model pricing (per 1K tokens) - as of 2024
    MODEL_PRICING = {
        "claude-3-5-sonnet-20241022": {"in": 0.003, "out": 0.015},
        "claude-3-5-haiku-20241022": {"in": 0.0008, "out": 0.004},
        "claude-3-opus-20240229": {"in": 0.015, "out": 0.075},
        "claude-3-sonnet-20240229": {"in": 0.003, "out": 0.015},
        "claude-3-haiku-20240307": {"in": 0.00025, "out": 0.00125},
    }

    @property
    def provider_type(self) -> ProviderType:
        return ProviderType.ANTHROPIC

    async def initialize(self) -> None:
        """Initialize Anthropic client."""
        api_key = self.config.api_key or os.getenv(self.config.api_key_env or "ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Anthropic API key not provided")

        self._client = AsyncAnthropic(
            api_key=api_key,
            timeout=self.config.timeout,
        )

    async def close(self) -> None:
        """Close Anthropic client."""
        if self._client:
            await self._client.close()

    def _convert_messages(self, messages: List[LLMMessage]) -> tuple[str, List[Dict]]:
        """Convert messages to Anthropic format (system prompt separate)."""
        system = ""
        anthropic_messages = []

        for msg in messages:
            if msg.role == "system":
                system += msg.content + "\n\n"
            else:
                anthropic_messages.append({
                    "role": msg.role if msg.role in ("user", "assistant") else "user",
                    "content": msg.content,
                })

        return system.strip(), anthropic_messages

    async def chat(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> LLMResponse:
        """Send chat completion to Anthropic."""
        system, anthropic_messages = self._convert_messages(messages)

        response = await self._client.messages.create(
            model=self.config.model,
            system=system if system else None,
            messages=anthropic_messages,
            temperature=temperature or self.config.temperature,
            max_tokens=max_tokens or self.config.max_tokens,
            stream=False,
        )

        content = "".join(block.text for block in response.content if block.type == "text")
        usage = {
            "prompt_tokens": response.usage.input_tokens,
            "completion_tokens": response.usage.output_tokens,
            "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
        }

        # Update pricing
        pricing = self.MODEL_PRICING.get(self.config.model, {})
        if pricing:
            self.config.cost_per_1k_in = pricing.get("in", self.config.cost_per_1k_in)
            self.config.cost_per_1k_out = pricing.get("out", self.config.cost_per_1k_out)

        return LLMResponse(
            content=content,
            model=self.config.model,
            provider=self.provider_type,
            usage=usage,
            cost_usd=self.calculate_cost(usage),
            finish_reason=response.stop_reason,
            metadata={"model": self.config.model},
        )

    async def stream_chat(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        """Stream chat from Anthropic."""
        system, anthropic_messages = self._convert_messages(messages)

        stream = await self._client.messages.create(
            model=self.config.model,
            system=system if system else None,
            messages=anthropic_messages,
            temperature=temperature or self.config.temperature,
            max_tokens=max_tokens or self.config.max_tokens,
            stream=True,
        )

        async for chunk in stream:
            if chunk.type == "content_block_delta" and chunk.delta.type == "text_delta":
                yield chunk.delta.text

    async def structured_output(
        self,
        messages: List[LLMMessage],
        schema: Dict[str, Any],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Get structured output from Anthropic using tool use."""
        import json

        # Convert schema to Anthropic tool format
        tool_schema = {
            "name": "structured_output",
            "description": "Output structured data",
            "input_schema": schema,
        }

        system, anthropic_messages = self._convert_messages(messages)
        system += "\n\nYou must use the structured_output tool to respond."

        response = await self._client.messages.create(
            model=self.config.model,
            system=system,
            messages=anthropic_messages,
            temperature=temperature or 0.0,
            max_tokens=max_tokens or self.config.max_tokens,
            tools=[tool_schema],
            tool_choice={"type": "tool", "name": "structured_output"},
        )

        # Extract tool result
        for block in response.content:
            if block.type == "tool_use" and block.name == "structured_output":
                return block.input

        return {}