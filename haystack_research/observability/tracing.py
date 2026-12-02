"""
Observability: Langfuse, Prometheus, Distributed Tracing.

Provides:
- Langfuse integration for LLM observability
- Prometheus metrics export
- OpenTelemetry distributed tracing
- Structured logging
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from functools import wraps
from typing import Any, Callable, Dict, Optional

from prometheus_client import Counter, Gauge, Histogram, generate_latest
from prometheus_client.core import CollectorRegistry

logger = logging.getLogger(__name__)


# Prometheus Metrics
REGISTRY = CollectorRegistry()

# Request metrics
http_requests_total = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
    registry=REGISTRY,
)

http_request_duration = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration",
    ["method", "endpoint"],
    registry=REGISTRY,
)

# LLM metrics
llm_requests_total = Counter(
    "llm_requests_total",
    "Total LLM requests",
    ["provider", "model", "status"],
    registry=REGISTRY,
)

llm_request_duration = Histogram(
    "llm_request_duration_seconds",
    "LLM request duration",
    ["provider", "model"],
    registry=REGISTRY,
)

llm_tokens_total = Counter(
    "llm_tokens_total",
    "Total tokens used",
    ["provider", "model", "type"],  # prompt, completion
    registry=REGISTRY,
)

llm_cost_total = Counter(
    "llm_cost_usd_total",
    "Total LLM cost in USD",
    ["provider", "model"],
    registry=REGISTRY,
)

# Research job metrics
research_jobs_total = Counter(
    "research_jobs_total",
    "Total research jobs",
    ["status"],
    registry=REGISTRY,
)

research_job_duration = Histogram(
    "research_job_duration_seconds",
    "Research job duration",
    registry=REGISTRY,
)

research_quality_score = Histogram(
    "research_quality_score",
    "Research quality score",
    registry=REGISTRY,
)

# Retrieval metrics
retrieval_requests_total = Counter(
    "retrieval_requests_total",
    "Total retrieval requests",
    ["retriever", "status"],
    registry=REGISTRY,
)

retrieval_duration = Histogram(
    "retrieval_duration_seconds",
    "Retrieval duration",
    ["retriever"],
    registry=REGISTRY,
)

retrieval_results_count = Histogram(
    "retrieval_results_count",
    "Number of results returned",
    ["retriever"],
    registry=REGISTRY,
)

# Ingestion metrics
ingestion_jobs_total = Counter(
    "ingestion_jobs_total",
    "Total ingestion jobs",
    ["source", "status"],
    registry=REGISTRY,
)

ingestion_duration = Histogram(
    "ingestion_duration_seconds",
    "Ingestion duration",
    ["source"],
    registry=REGISTRY,
)

documents_ingested = Counter(
    "documents_ingested_total",
    "Total documents ingested",
    ["source"],
    registry=REGISTRY,
)

# Active connections
active_connections = Gauge(
    "active_connections",
    "Active SSE connections",
    registry=REGISTRY,
)

# Queue metrics
queue_size = Gauge(
    "celery_queue_size",
    "Celery queue size",
    ["queue"],
    registry=REGISTRY,
)


class PrometheusMetrics:
    """Prometheus metrics collector."""

    @staticmethod
    def get_metrics() -> bytes:
        """Get Prometheus metrics output."""
        return generate_latest(REGISTRY)

    @staticmethod
    def record_http_request(method: str, endpoint: str, status: int, duration: float):
        """Record HTTP request metrics."""
        http_requests_total.labels(
            method=method, endpoint=endpoint, status=str(status)
        ).inc()
        http_request_duration.labels(
            method=method, endpoint=endpoint
        ).observe(duration)

    @staticmethod
    def record_llm_request(
        provider: str,
        model: str,
        status: str,
        duration: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost: float = 0.0,
    ):
        """Record LLM request metrics."""
        llm_requests_total.labels(
            provider=provider, model=model, status=status
        ).inc()
        llm_request_duration.labels(
            provider=provider, model=model
        ).observe(duration)

        if prompt_tokens:
            llm_tokens_total.labels(
                provider=provider, model=model, type="prompt"
            ).inc(prompt_tokens)
        if completion_tokens:
            llm_tokens_total.labels(
                provider=provider, model=model, type="completion"
            ).inc(completion_tokens)
        if cost:
            llm_cost_total.labels(
                provider=provider, model=model
            ).inc(cost)

    @staticmethod
    def record_research_job(status: str, duration: float, quality_score: Optional[float] = None):
        """Record research job metrics."""
        research_jobs_total.labels(status=status).inc()
        research_job_duration.observe(duration)
        if quality_score is not None:
            research_quality_score.observe(quality_score)

    @staticmethod
    def record_retrieval(retriever: str, status: str, duration: float, count: int):
        """Record retrieval metrics."""
        retrieval_requests_total.labels(retriever=retriever, status=status).inc()
        retrieval_duration.labels(retriever=retriever).observe(duration)
        retrieval_results_count.labels(retriever=retriever).observe(count)

    @staticmethod
    def record_ingestion(source: str, status: str, duration: float, count: int = 0):
        """Record ingestion metrics."""
        ingestion_jobs_total.labels(source=source, status=status).inc()
        ingestion_duration.labels(source=source).observe(duration)
        if count:
            documents_ingested.labels(source=source).inc(count)

    @staticmethod
    def set_active_connections(count: int):
        """Set active SSE connections."""
        active_connections.set(count)

    @staticmethod
    def set_queue_size(queue: str, size: int):
        """Set Celery queue size."""
        queue_size.labels(queue=queue).set(size)


# Langfuse Integration
class LangfuseClient:
    """Langfuse client for LLM observability."""

    def __init__(
        self,
        public_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        host: Optional[str] = None,
        enabled: bool = True,
    ):
        self.enabled = enabled
        self._client = None

        if enabled:
            public_key = public_key or os.getenv("LANGFUSE_PUBLIC_KEY")
            secret_key = secret_key or os.getenv("LANGFUSE_SECRET_KEY")
            host = host or os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

            if public_key and secret_key:
                try:
                    from langfuse import Langfuse
                    self._client = Langfuse(
                        public_key=public_key,
                        secret_key=secret_key,
                        host=host,
                    )
                    logger.info("Langfuse client initialized")
                except ImportError:
                    logger.warning("Langfuse not installed, skipping")
                    self.enabled = False
            else:
                logger.warning("Langfuse credentials not provided, skipping")
                self.enabled = False

    def trace(
        self,
        name: str,
        input: Optional[Any] = None,
        output: Optional[Any] = None,
        metadata: Optional[Dict] = None,
        tags: Optional[list] = None,
    ) -> Optional[Any]:
        """Create a trace."""
        if not self.enabled or not self._client:
            return None

        return self._client.trace(
            name=name,
            input=input,
            output=output,
            metadata=metadata,
            tags=tags,
        )

    def generation(
        self,
        trace_id: str,
        name: str,
        model: str,
        input: Any,
        output: Any,
        usage: Optional[Dict] = None,
        cost: Optional[float] = None,
        metadata: Optional[Dict] = None,
    ) -> Optional[Any]:
        """Create a generation (LLM call)."""
        if not self.enabled or not self._client:
            return None

        return self._client.generation(
            trace_id=trace_id,
            name=name,
            model=model,
            input=input,
            output=output,
            usage=usage,
            cost=cost,
            metadata=metadata,
        )

    def span(
        self,
        trace_id: str,
        name: str,
        input: Optional[Any] = None,
        output: Optional[Any] = None,
        metadata: Optional[Dict] = None,
    ) -> Optional[Any]:
        """Create a span (intermediate step)."""
        if not self.enabled or not self._client:
            return None

        return self._client.span(
            trace_id=trace_id,
            name=name,
            input=input,
            output=output,
            metadata=metadata,
        )

    def score(
        self,
        trace_id: str,
        name: str,
        value: float,
        comment: Optional[str] = None,
    ):
        """Add a score to trace."""
        if not self.enabled or not self._client:
            return

        self._client.score(
            trace_id=trace_id,
            name=name,
            value=value,
            comment=comment,
        )

    def flush(self):
        """Flush pending events."""
        if self._client:
            self._client.flush()


# Global Langfuse client
_langfuse_client: Optional[LangfuseClient] = None


def get_langfuse_client() -> LangfuseClient:
    """Get or create global Langfuse client."""
    global _langfuse_client
    if _langfuse_client is None:
        _langfuse_client = LangfuseClient()
    return _langfuse_client


def init_langfuse(
    public_key: str,
    secret_key: str,
    host: str = "https://cloud.langfuse.com",
) -> LangfuseClient:
    """Initialize Langfuse with credentials."""
    global _langfuse_client
    _langfuse_client = LangfuseClient(
        public_key=public_key,
        secret_key=secret_key,
        host=host,
    )
    return _langfuse_client


# Decorators for automatic tracing
def trace_llm_call(provider: str, model: str):
    """Decorator to trace LLM calls."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            start = time.time()
            client = get_langfuse_client()
            trace = client.trace(
                name=f"llm_{provider}_{model}",
                metadata={"provider": provider, "model": model},
            )
            trace_id = trace.id if trace else None

            try:
                result = await func(*args, **kwargs)
                duration = time.time() - start

                # Record metrics
                PrometheusMetrics.record_llm_request(
                    provider=provider,
                    model=model,
                    status="success",
                    duration=duration,
                    prompt_tokens=getattr(result, "usage", {}).get("prompt_tokens", 0),
                    completion_tokens=getattr(result, "usage", {}).get("completion_tokens", 0),
                    cost=getattr(result, "cost_usd", 0),
                )

                # Langfuse generation
                if trace_id:
                    client.generation(
                        trace_id=trace_id,
                        name=f"{provider}_generation",
                        model=model,
                        input={"args": str(args), "kwargs": str(kwargs)},
                        output=str(result),
                        usage=getattr(result, "usage", {}),
                        cost=getattr(result, "cost_usd", 0),
                    )

                return result
            except Exception as e:
                duration = time.time() - start
                PrometheusMetrics.record_llm_request(
                    provider=provider,
                    model=model,
                    status="error",
                    duration=duration,
                )
                if trace_id:
                    client.span(
                        trace_id=trace_id,
                        name="error",
                        output=str(e),
                    )
                raise

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            start = time.time()
            client = get_langfuse_client()
            trace = client.trace(
                name=f"llm_{provider}_{model}",
                metadata={"provider": provider, "model": model},
            )
            trace_id = trace.id if trace else None

            try:
                result = func(*args, **kwargs)
                duration = time.time() - start

                PrometheusMetrics.record_llm_request(
                    provider=provider,
                    model=model,
                    status="success",
                    duration=duration,
                    prompt_tokens=getattr(result, "usage", {}).get("prompt_tokens", 0),
                    completion_tokens=getattr(result, "usage", {}).get("completion_tokens", 0),
                    cost=getattr(result, "cost_usd", 0),
                )

                if trace_id:
                    client.generation(
                        trace_id=trace_id,
                        name=f"{provider}_generation",
                        model=model,
                        input={"args": str(args), "kwargs": str(kwargs)},
                        output=str(result),
                        usage=getattr(result, "usage", {}),
                        cost=getattr(result, "cost_usd", 0),
                    )

                return result
            except Exception as e:
                duration = time.time() - start
                PrometheusMetrics.record_llm_request(
                    provider=provider,
                    model=model,
                    status="error",
                    duration=duration,
                )
                if trace_id:
                    client.span(
                        trace_id=trace_id,
                        name="error",
                        output=str(e),
                    )
                raise

        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


def trace_retrieval(retriever_name: str):
    """Decorator to trace retrieval calls."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            start = time.time()
            client = get_langfuse_client()
            trace = client.trace(
                name=f"retrieval_{retriever_name}",
                metadata={"retriever": retriever_name},
            )
            trace_id = trace.id if trace else None

            try:
                result = await func(*args, **kwargs)
                duration = time.time() - start
                count = len(result) if isinstance(result, list) else 0

                PrometheusMetrics.record_retrieval(
                    retriever=retriever_name,
                    status="success",
                    duration=duration,
                    count=count,
                )

                if trace_id:
                    client.span(
                        trace_id=trace_id,
                        name="retrieval",
                        output={"count": count},
                    )

                return result
            except Exception as e:
                duration = time.time() - start
                PrometheusMetrics.record_retrieval(
                    retriever=retriever_name,
                    status="error",
                    duration=duration,
                    count=0,
                )
                if trace_id:
                    client.span(
                        trace_id=trace_id,
                        name="error",
                        output=str(e),
                    )
                raise

        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            start = time.time()
            try:
                result = func(*args, **kwargs)
                duration = time.time() - start
                count = len(result) if isinstance(result, list) else 0
                PrometheusMetrics.record_retrieval(
                    retriever=retriever_name,
                    status="success",
                    duration=duration,
                    count=count,
                )
                return result
            except Exception as e:
                duration = time.time() - start
                PrometheusMetrics.record_retrieval(
                    retriever=retriever_name,
                    status="error",
                    duration=duration,
                    count=0,
                )
                raise

        return async_wrapper if asyncio.iscoroutinefunction(func) else sync_wrapper

    return decorator


@contextmanager
def trace_operation(name: str, metadata: Optional[Dict] = None):
    """Context manager for tracing operations."""
    client = get_langfuse_client()
    trace = client.trace(name=name, metadata=metadata)
    trace_id = trace.id if trace else None

    start = time.time()
    try:
        yield trace
    except Exception as e:
        if trace_id:
            client.span(trace_id=trace_id, name="error", output=str(e))
        raise
    finally:
        duration = time.time() - start
        if trace_id:
            client.span(
                trace_id=trace_id,
                name="duration",
                output={"seconds": duration},
            )


# OpenTelemetry Tracing (optional)
def setup_opentelemetry(
    service_name: str = "haystack-research",
    endpoint: Optional[str] = None,
):
    """Setup OpenTelemetry tracing."""
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.sdk.resources import Resource

        resource = Resource.create({"service.name": service_name})
        provider = TracerProvider(resource=resource)

        if endpoint:
            exporter = OTLPSpanExporter(endpoint=endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))

        trace.set_tracer_provider(provider)
        logger.info("OpenTelemetry tracing initialized")

        return trace.get_tracer(__name__)
    except ImportError:
        logger.warning("OpenTelemetry not installed, skipping")
        return None


def get_tracer(name: str):
    """Get OpenTelemetry tracer."""
    try:
        from opentelemetry import trace
        return trace.get_tracer(name)
    except Exception:
        return None