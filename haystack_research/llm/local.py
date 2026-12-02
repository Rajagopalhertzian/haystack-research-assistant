"""
Ollama Local LLM Provider.

Runs models locally via Ollama server.
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

from haystack_research.llm.base import (
    BaseLLMProvider, LLMMessage, LLMResponse, ProviderConfig, ProviderType
)


class OllamaProvider(BaseLLMProvider):
    """Ollama local LLM provider."""

    @property
    def provider_type(self) -> ProviderType:
        return ProviderType.LOCAL

    async def initialize(self) -> None:
        """Initialize HTTP client for Ollama."""
        base_url = self.config.base_url or "http://localhost:11434"
        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(self.config.timeout),
        )
        # Verify connection
        try:
            response = await self._client.get("/api/tags")
            response.raise_for_status()
            models = response.json().get("models", [])
            model_names = [m["name"] for m in models]
            if self.config.model not in model_names:
                # Try to pull the model
                await self._pull_model()
        except Exception as e:
            raise RuntimeError(f"Failed to connect to Ollama at {base_url}: {e}")

    async def _pull_model(self) -> None:
        """Pull model if not available."""
        import asyncio
        async with httpx.AsyncClient(timeout=httpx.Timeout(300)) as client:
            response = await client.post(
                f"{self._client.base_url}/api/pull",
                json={"name": self.config.model, "stream": False},
            )
            response.raise_for_status()

    async def close(self) -> None:
        """Close HTTP client."""
        if self._client:
            await self._client.aclose()

    async def chat(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> LLMResponse:
        """Send chat completion to Ollama."""
        payload = {
            "model": self.config.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {
                "temperature": temperature or self.config.temperature,
                "num_predict": max_tokens or self.config.max_tokens,
            },
        }

        response = await self._client.post("/api/chat", json=payload)
        response.raise_for_status()
        data = response.json()

        content = data.get("message", {}).get("content", "")
        usage = {
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
            "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
        }

        return LLMResponse(
            content=content,
            model=self.config.model,
            provider=self.provider_type,
            usage=usage,
            cost_usd=self.calculate_cost(usage),
            finish_reason=data.get("done_reason"),
            metadata={"done": data.get("done", True)},
        )

    async def stream_chat(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        """Stream chat from Ollama."""
        payload = {
            "model": self.config.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "options": {
                "temperature": temperature or self.config.temperature,
                "num_predict": max_tokens or self.config.max_tokens,
            },
        }

        async with self._client.stream("POST", "/api/chat", json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.strip():
                    import json
                    data = json.loads(line)
                    if "message" in data and "content" in data["message"]:
                        yield data["message"]["content"]

    async def structured_output(
        self,
        messages: List[LLMMessage],
        schema: Dict[str, Any],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Get structured output from Ollama using format parameter."""
        # Add schema instruction to system message
        schema_instruction = f"\n\nRespond with valid JSON matching this schema: {schema}"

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

        payload = {
            "model": self.config.model,
            "messages": [{"role": m.role, "content": m.content} for m in enhanced_messages],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": temperature or 0.0,  # Low temp for structured output
                "num_predict": max_tokens or self.config.max_tokens,
            },
        }

        response = await self._client.post("/api/chat", json=payload)
        response.raise_for_status()
        data = response.json()

        content = data.get("message", {}).get("content", "{}")
        import json
        return json.loads(content)