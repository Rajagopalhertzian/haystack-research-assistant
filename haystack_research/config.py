"""
Configuration management for Haystack Research Assistant.

Uses Pydantic Settings with YAML file support and environment variable overrides.
All config values can be overridden via environment variables with prefix HAYSTACK_.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseConfig(BaseSettings):
    """PostgreSQL database configuration."""

    host: str = "localhost"
    port: int = 5432
    username: str = "postgres"
    password: str = "postgres"
    name: str = "haystack_research"
    pool_size: int = 10
    max_overflow: int = 20
    pool_timeout: int = 30
    pool_recycle: int = 3600
    echo: bool = False

    @property
    def url(self) -> str:
        """Get async database URL."""
        return f"postgresql+asyncpg://{self.username}:{self.password}@{self.host}:{self.port}/{self.name}"

    @property
    def sync_url(self) -> str:
        """Get sync database URL for Alembic."""
        return f"postgresql://{self.username}:{self.password}@{self.host}:{self.port}/{self.name}"


class RedisConfig(BaseSettings):
    """Redis configuration."""

    host: str = "localhost"
    port: int = 6379
    password: str = ""
    db: int = 0
    max_connections: int = 50
    socket_timeout: int = 5
    socket_connect_timeout: int = 5

    @property
    def url(self) -> str:
        """Get Redis URL."""
        if self.password:
            return f"redis://:{self.password}@{self.host}:{self.port}/{self.db}"
        return f"redis://{self.host}:{self.port}/{self.db}"


class CeleryConfig(BaseSettings):
    """Celery configuration."""

    broker_url: str = "redis://localhost:6379/1"
    result_backend: str = "redis://localhost:6379/2"
    task_serializer: str = "json"
    result_serializer: str = "json"
    accept_content: List[str] = ["json"]
    timezone: str = "UTC"
    enable_utc: bool = True
    task_track_started: bool = True
    task_time_limit: int = 3600
    task_soft_time_limit: int = 3000
    worker_prefetch_multiplier: int = 4
    worker_max_tasks_per_child: int = 1000
    beat_schedule: Dict[str, Dict[str, Any]] = {}


class QdrantConfig(BaseSettings):
    """Qdrant vector database configuration."""

    host: str = "localhost"
    port: int = 6333
    grpc_port: int = 6334
    api_key: str = ""
    https: bool = False
    prefer_grpc: bool = True
    timeout: int = 30
    collections: Dict[str, str] = {}


class StorageConfig(BaseSettings):
    """S3/MinIO storage configuration."""

    type: str = "s3"
    bucket: str = "haystack-research-pdfs"
    region: str = "us-east-1"
    endpoint_url: str = ""
    access_key: str = ""
    secret_key: str = ""
    public_url: str = ""


class ProviderConfig(BaseSettings):
    """LLM Provider configuration."""

    type: str
    model: str
    api_key_env: str = ""
    base_url: str = ""
    enabled: bool = True
    max_tokens: int = 8192
    temperature: float = 0.1
    timeout: int = 60
    supports_structured_output: bool = True
    supports_streaming: bool = True
    cost_per_1k_in: float = 0.0
    cost_per_1k_out: float = 0.0

    # Optional Azure OpenAI fields
    azure_endpoint: str = ""
    azure_deployment: str = ""
    api_version: str = ""

    def get_api_key(self) -> str:
        """Get API key from environment."""
        if self.api_key_env:
            return os.getenv(self.api_key_env, "")
        return ""


class CostControlsConfig(BaseSettings):
    """Cost control configuration."""

    daily_budget_usd: float = 10.0
    per_query_limit_usd: float = 0.50
    prefer_local_when_possible: bool = True
    log_all_costs: bool = True
    alert_threshold_pct: int = 80


class LLMConfig(BaseSettings):
    """LLM Router configuration."""

    routing_rules: Dict[str, str] = {}
    fallbacks: Dict[str, List[str]] = {}
    providers: Dict[str, ProviderConfig] = {}
    cost_controls: CostControlsConfig = CostControlsConfig()


class EmbeddingConfig(BaseSettings):
    """Embedding model configuration."""

    model: str = "BAAI/bge-m3"
    dimensions: int = 1024
    batch_size: int = 32
    normalize: bool = True
    device: str = "cuda"
    max_length: int = 8192


class EmbeddingsConfig(BaseSettings):
    """All embedding configurations."""

    text: EmbeddingConfig = EmbeddingConfig(model="BAAI/bge-m3", dimensions=1024)
    tables: EmbeddingConfig = EmbeddingConfig(model="microsoft/TableBERT-base", dimensions=768)
    figures: EmbeddingConfig = EmbeddingConfig(model="openai/clip-vit-base-patch32", dimensions=512)


class RetrievalConfig(BaseSettings):
    """Retrieval configuration."""

    hybrid: Dict[str, Union[float, int]] = Field(default_factory=dict)
    reranker: Dict[str, Any] = Field(default_factory=dict)
    default_top_k: int = 10
    max_top_k: int = 100
    citation_graph: Dict[str, Any] = Field(default_factory=dict)


class IngestionConfig(BaseSettings):
    """Document ingestion configuration."""

    pdf: Dict[str, Any] = Field(default_factory=dict)
    chunking: Dict[str, Any] = Field(default_factory=dict)
    batch_size: int = 10
    max_concurrent_downloads: int = 5
    download_timeout: int = 120
    arxiv: Dict[str, Any] = Field(default_factory=dict)
    pubmed: Dict[str, Any] = Field(default_factory=dict)
    patents: Dict[str, Any] = Field(default_factory=dict)


class EvaluationConfig(BaseSettings):
    """Evaluation configuration."""

    golden_set_path: str = "tests/evaluation/golden_set.jsonl"
    ragas_metrics: List[str] = Field(default_factory=list)
    custom_metrics: List[str] = Field(default_factory=list)
    thresholds: Dict[str, float] = Field(default_factory=dict)
    runner: Dict[str, Any] = Field(default_factory=dict)


class LangfuseConfig(BaseSettings):
    """Langfuse observability configuration."""

    enabled: bool = False
    host: str = "https://cloud.langfuse.com"
    public_key_env: str = "LANGFUSE_PUBLIC_KEY"
    secret_key_env: str = "LANGFUSE_SECRET_KEY"
    project_name: str = "haystack-research"
    flush_interval: int = 10


class LangSmithConfig(BaseSettings):
    """LangSmith observability configuration."""

    enabled: bool = False
    api_key_env: str = "LANGSMITH_API_KEY"
    project: str = "haystack-research"
    endpoint: str = "https://api.smith.langchain.com"


class MetricsConfig(BaseSettings):
    """Prometheus metrics configuration."""

    enabled: bool = True
    port: int = 9090
    path: str = "/metrics"


class TracingConfig(BaseSettings):
    """OpenTelemetry tracing configuration."""

    enabled: bool = True
    sample_rate: float = 0.1
    exporter: str = "console"
    otlp_endpoint: str = ""


class ObservabilityConfig(BaseSettings):
    """Observability configuration."""

    langfuse: LangfuseConfig = LangfuseConfig()
    langsmith: LangSmithConfig = LangSmithConfig()
    metrics: MetricsConfig = MetricsConfig()
    tracing: TracingConfig = TracingConfig()


class SecurityConfig(BaseSettings):
    """Security configuration."""

    cors_enabled: bool = True
    cors_allow_origins: List[str] = ["*"]
    cors_allow_credentials: bool = True
    cors_allow_methods: List[str] = ["*"]
    cors_allow_headers: List[str] = ["*"]
    rate_limit_enabled: bool = True
    rate_limit_requests_per_minute: int = 60
    rate_limit_requests_per_hour: int = 1000
    rate_limit_burst: int = 10
    api_keys_enabled: bool = False
    api_keys_header_name: str = "X-API-Key"
    api_keys_env: str = "API_KEYS"


class ExternalAPIsConfig(BaseSettings):
    """External API configuration."""

    arxiv: Dict[str, Any] = Field(default_factory=dict)
    pubmed: Dict[str, Any] = Field(default_factory=dict)
    crossref: Dict[str, Any] = Field(default_factory=dict)
    semantic_scholar: Dict[str, Any] = Field(default_factory=dict)
    google_patents: Dict[str, Any] = Field(default_factory=dict)


class FeaturesConfig(BaseSettings):
    """Feature flags."""

    enable_streaming: bool = True
    enable_feedback: bool = True
    enable_export_pdf: bool = True
    enable_export_markdown: bool = True
    enable_citation_graph: bool = True
    enable_multi_agent: bool = True
    enable_cost_tracking: bool = True


class ServerConfig(BaseSettings):
    """Server configuration."""

    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    timeout: int = 300
    keepalive: int = 5


class Settings(BaseSettings):
    """Main application settings."""

    model_config = SettingsConfigDict(
        env_prefix="HAYSTACK_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        env_file=".env",
        env_file_encoding="utf-8",
    )

    # App metadata
    name: str = "haystack-research-assistant"
    version: str = "0.1.0"
    environment: str = "development"
    debug: bool = True
    log_level: str = "INFO"
    api_prefix: str = "/api/v1"

    # Component configs
    server: ServerConfig = ServerConfig()
    database: DatabaseConfig = DatabaseConfig()
    redis: RedisConfig = RedisConfig()
    celery: CeleryConfig = CeleryConfig()
    qdrant: QdrantConfig = QdrantConfig()
    storage: StorageConfig = StorageConfig()
    llm: LLMConfig = LLMConfig()
    embeddings: EmbeddingsConfig = EmbeddingsConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    ingestion: IngestionConfig = IngestionConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    observability: ObservabilityConfig = ObservabilityConfig()
    security: SecurityConfig = SecurityConfig()
    external_apis: ExternalAPIsConfig = ExternalAPIsConfig()
    features: FeaturesConfig = FeaturesConfig()

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "Settings":
        """Load settings from YAML file with env var overrides."""
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def get_provider(self, name: str) -> Optional[ProviderConfig]:
        """Get provider config by name."""
        return self.llm.providers.get(name)

    def get_routing_provider(self, task_type: str) -> Optional[ProviderConfig]:
        """Get provider for a task type based on routing rules."""
        provider_name = self.llm.routing_rules.get(task_type)
        if provider_name:
            return self.get_provider(provider_name)
        return None

    def get_fallback_providers(self, task_type: str) -> List[ProviderConfig]:
        """Get fallback providers for a task type."""
        fallbacks = self.llm.fallbacks.get(task_type, [])
        return [self.get_provider(name) for name in fallbacks if self.get_provider(name)]


# Global settings instance
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get global settings instance (singleton)."""
    global _settings
    if _settings is None:
        config_path = Path(os.getenv("HAYSTACK_CONFIG_PATH", "config.yaml"))
        if config_path.exists():
            _settings = Settings.from_yaml(config_path)
        else:
            _settings = Settings()
    return _settings


def reload_settings() -> Settings:
    """Reload settings from config file."""
    global _settings
    config_path = Path(os.getenv("HAYSTACK_CONFIG_PATH", "config.yaml"))
    if config_path.exists():
        _settings = Settings.from_yaml(config_path)
    else:
        _settings = Settings()
    return _settings