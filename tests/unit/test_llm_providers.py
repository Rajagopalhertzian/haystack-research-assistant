"""
Unit tests for LLM Providers.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from haystack_research.llm.base import ProviderConfig, ProviderType, LLMMessage, LLMResponse
from haystack_research.llm.local import OllamaProvider
from haystack_research.llm.groq import GroqProvider
from haystack_research.llm.openai import OpenAIProvider
from haystack_research.llm.anthropic import AnthropicProvider
from haystack_research.llm.router import LLMRouter, TaskType, TaskClassifier, RouterConfig, RoutingRule


class TestLLMMessage:
    """Test LLMMessage model."""

    def test_create_message(self):
        msg = LLMMessage(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"
        assert msg.name is None

    def test_create_message_with_name(self):
        msg = LLMMessage(role="assistant", content="Hi", name="assistant")
        assert msg.name == "assistant"


class TestProviderConfig:
    """Test ProviderConfig model."""

    def test_default_config(self):
        config = ProviderConfig(type=ProviderType.LOCAL, model="llama3.1:8b")
        assert config.type == ProviderType.LOCAL
        assert config.model == "llama3.1:8b"
        assert config.enabled is True
        assert config.temperature == 0.1
        assert config.max_tokens == 8192


class TestOllamaProvider:
    """Test OllamaProvider."""

    @pytest.fixture
    def provider(self):
        config = ProviderConfig(type=ProviderType.LOCAL, model="llama3.1:8b")
        return OllamaProvider(config)

    @pytest.mark.asyncio
    async def test_initialize_success(self, provider):
        with patch("httpx.AsyncClient.get") as mock_get:
            # Use MagicMock for response, not AsyncMock, so json() returns the dict directly
            mock_response = MagicMock()
            mock_response.json.return_value = {"models": [{"name": "llama3.1:8b"}]}
            mock_response.raise_for_status = MagicMock()
            mock_get.return_value = mock_response

            await provider.initialize()
            assert provider._client is not None

    @pytest.mark.asyncio
    async def test_chat(self, provider):
        provider._client = AsyncMock()
        provider._client.post = AsyncMock()
        # Use MagicMock for response so json() returns dict directly
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "message": {"content": "Hello there!"},
            "prompt_eval_count": 10,
            "eval_count": 20,
            "done_reason": "stop",
            "done": True,
        }
        mock_response.raise_for_status = MagicMock()
        provider._client.post.return_value = mock_response

        messages = [LLMMessage(role="user", content="Hello")]
        response = await provider.chat(messages)

        assert isinstance(response, LLMResponse)
        assert response.content == "Hello there!"
        assert response.provider == ProviderType.LOCAL
        assert response.usage["total_tokens"] == 30

    @pytest.mark.asyncio
    async def test_structured_output(self, provider):
        provider._client = AsyncMock()
        provider._client.post = AsyncMock()
        # Use MagicMock for response so json() returns dict directly
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "message": {"content": '{"name": "test", "value": 42}'},
            "prompt_eval_count": 10,
            "eval_count": 20,
        }
        mock_response.raise_for_status = MagicMock()
        provider._client.post.return_value = mock_response

        messages = [LLMMessage(role="user", content="Generate JSON")]
        schema = {"type": "object", "properties": {"name": {"type": "string"}, "value": {"type": "integer"}}}
        result = await provider.structured_output(messages, schema)

        assert result == {"name": "test", "value": 42}


class TestGroqProvider:
    """Test GroqProvider."""

    @pytest.fixture
    def provider(self):
        config = ProviderConfig(type=ProviderType.GROQ, model="llama-3.1-70b-versatile")
        return GroqProvider(config)

    @pytest.mark.asyncio
    async def test_chat(self, provider):
        with patch("groq.AsyncGroq") as mock_client_class:
            mock_client = AsyncMock()
            mock_client_class.return_value = mock_client

            # Create proper nested mocks with explicit attributes
            # Groq API has finish_reason on choice, not message
            mock_message = MagicMock()
            mock_message.content = "Hello from Groq!"

            mock_choice = MagicMock()
            mock_choice.message = mock_message
            mock_choice.finish_reason = "stop"

            mock_response = MagicMock()
            mock_response.choices = [mock_choice]
            mock_response.usage = MagicMock()
            mock_response.usage.prompt_tokens = 10
            mock_response.usage.completion_tokens = 20
            mock_response.usage.total_tokens = 30

            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

            provider._client = mock_client

            messages = [LLMMessage(role="user", content="Hello")]
            response = await provider.chat(messages)

            assert response.content == "Hello from Groq!"
            assert response.provider == ProviderType.GROQ


class TestOpenAIProvider:
    """Test OpenAIProvider."""

    @pytest.fixture
    def provider(self):
        config = ProviderConfig(type=ProviderType.OPENAI, model="gpt-4o-mini")
        return OpenAIProvider(config)

    @pytest.mark.asyncio
    async def test_chat(self, provider):
        with patch("openai.AsyncOpenAI") as mock_client_class:
            mock_client = AsyncMock()
            mock_client_class.return_value = mock_client

            # Create proper nested mocks with explicit attributes
            # OpenAI API has finish_reason on choice, not message
            mock_message = MagicMock()
            mock_message.content = "Hello from OpenAI!"

            mock_choice = MagicMock()
            mock_choice.message = mock_message
            mock_choice.finish_reason = "stop"

            mock_response = MagicMock()
            mock_response.choices = [mock_choice]
            mock_response.usage = MagicMock()
            mock_response.usage.prompt_tokens = 10
            mock_response.usage.completion_tokens = 20
            mock_response.usage.total_tokens = 30

            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

            provider._client = mock_client

            messages = [LLMMessage(role="user", content="Hello")]
            response = await provider.chat(messages)

            assert response.content == "Hello from OpenAI!"
            assert response.provider == ProviderType.OPENAI


class TestAnthropicProvider:
    """Test AnthropicProvider."""

    @pytest.fixture
    def provider(self):
        config = ProviderConfig(type=ProviderType.ANTHROPIC, model="claude-3-5-haiku-20241022")
        return AnthropicProvider(config)

    @pytest.mark.asyncio
    async def test_convert_messages(self, provider):
        messages = [
            LLMMessage(role="system", content="You are helpful"),
            LLMMessage(role="user", content="Hello"),
            LLMMessage(role="assistant", content="Hi there!"),
        ]

        system, anthropic_messages = provider._convert_messages(messages)

        assert system == "You are helpful"
        assert len(anthropic_messages) == 2
        assert anthropic_messages[0]["role"] == "user"
        assert anthropic_messages[0]["content"] == "Hello"
        assert anthropic_messages[1]["role"] == "assistant"
        assert anthropic_messages[1]["content"] == "Hi there!"


class TestTaskClassifier:
    """Test TaskClassifier."""

    def test_classify_extraction(self):
        messages = [LLMMessage(role="user", content="Extract the key findings from this paper")]
        task = TaskClassifier.classify(messages)
        assert task == TaskType.EXTRACTION

    def test_classify_planning(self):
        messages = [LLMMessage(role="user", content="Plan a research approach for this topic")]
        task = TaskClassifier.classify(messages)
        assert task == TaskType.PLANNING

    def test_classify_reasoning(self):
        messages = [LLMMessage(role="user", content="Analyze and compare these two methodologies")]
        task = TaskClassifier.classify(messages)
        assert task == TaskType.REASONING

    def test_classify_summarization(self):
        messages = [LLMMessage(role="user", content="Summarize this document")]
        task = TaskClassifier.classify(messages)
        assert task == TaskType.SUMMARIZATION

    def test_classify_with_schema(self):
        messages = [LLMMessage(role="user", content="Get data")]
        schema = {"type": "object"}
        task = TaskClassifier.classify(messages, schema)
        assert task == TaskType.EXTRACTION


class TestLLMRouter:
    """Test LLMRouter."""

    @pytest.fixture
    def router(self):
        config = RouterConfig(prefer_local=True)
        return LLMRouter(config)

    def test_select_provider_prefers_local(self, router):
        providers = router._select_provider(TaskType.QUESTION_ANSWERING)
        assert ProviderType.LOCAL in providers
        # Local should be first when prefer_local is True
        assert providers[0] == ProviderType.LOCAL

    def test_select_provider_for_extraction(self, router):
        providers = router._select_provider(TaskType.EXTRACTION, requires_structured=True)
        # Should prefer providers with structured output support
        assert ProviderType.OPENAI in providers
        assert ProviderType.ANTHROPIC in providers

    def test_routing_rules_exist(self, router):
        assert len(router.config.routing_rules) > 0
        task_types = [r.task_type for r in router.config.routing_rules]
        assert TaskType.PLANNING in task_types
        assert TaskType.EXTRACTION in task_types
        assert TaskType.REASONING in task_types


class TestProviderRegistry:
    """Test ProviderRegistry."""

    def test_register_and_get(self):
        from haystack_research.llm.base import ProviderRegistry, BaseLLMProvider

        registry = ProviderRegistry()

        class MockProvider(BaseLLMProvider):
            @property
            def provider_type(self):
                return ProviderType.LOCAL

            async def initialize(self): pass
            async def close(self): pass
            async def chat(self, messages, **kwargs): pass
            async def stream_chat(self, messages, **kwargs): pass
            async def structured_output(self, messages, schema, **kwargs): pass

        config = ProviderConfig(type=ProviderType.LOCAL, model="test")
        provider = MockProvider(config)

        registry.register("test", provider, config)
        assert registry.get("test") == provider
        assert registry.get_config("test") == config
        assert "test" in registry.list_providers()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])