"""
Haystack Research Assistant - Main FastAPI Application.

Entry point for the API server with all routes, middleware, and lifecycle management.
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from typing import Any, Dict

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram, generate_latest
from starlette.middleware.base import BaseHTTPMiddleware

from haystack_research.config import get_settings
from haystack_research.api.routes import research, feedback, sources
from haystack_research.storage.database import init_db, close_db
from haystack_research.observability.langfuse import init_langfuse, shutdown_langfuse
from haystack_research.observability.tracing import init_tracing, shutdown_tracing
from haystack_research.observability.metrics import init_metrics

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer(),
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger(__name__)

# Prometheus metrics
REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "endpoint"],
)


class MetricsMiddleware(BaseHTTPMiddleware):
    """Middleware to collect Prometheus metrics."""

    async def dispatch(self, request: Request, call_next):
        method = request.method
        path = request.url.path

        with REQUEST_LATENCY.labels(method=method, endpoint=path).time():
            response = await call_next(request)

        REQUEST_COUNT.labels(
            method=method,
            endpoint=path,
            status=response.status_code,
        ).inc()

        return response


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Middleware to log requests."""

    async def dispatch(self, request: Request, call_next):
        logger.info(
            "request_started",
            method=request.method,
            path=request.url.path,
            query_params=dict(request.query_params),
            client=request.client.host if request.client else "unknown",
        )

        response = await call_next(request)

        logger.info(
            "request_completed",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
        )

        return response


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    settings = get_settings()

    # Startup
    logger.info("application_starting", version=settings.version, environment=settings.environment)

    # Initialize database
    await init_db()
    logger.info("database_initialized")

    # Initialize observability
    if settings.observability.langfuse.enabled:
        await init_langfuse()
        logger.info("langfuse_initialized")

    if settings.observability.langsmith.enabled:
        logger.info("langsmith_enabled")

    if settings.observability.tracing.enabled:
        init_tracing()
        logger.info("tracing_initialized")

    if settings.observability.metrics.enabled:
        init_metrics()
        logger.info("metrics_initialized")

    # Log configuration summary
    logger.info(
        "configuration_loaded",
        llm_providers=list(settings.llm.providers.keys()),
        enabled_providers=[k for k, v in settings.llm.providers.items() if v.enabled],
        routing_rules=settings.llm.routing_rules,
    )

    yield

    # Shutdown
    logger.info("application_shutting_down")

    await close_db()
    logger.info("database_closed")

    if settings.observability.langfuse.enabled:
        await shutdown_langfuse()
        logger.info("langfuse_shutdown")

    if settings.observability.tracing.enabled:
        shutdown_tracing()
        logger.info("tracing_shutdown")


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title="Haystack Research Assistant",
        description="Multi-Agent Academic Research Assistant with Haystack 2.x",
        version=settings.version,
        docs_url="/docs" if settings.debug else None,
        redoc_url="/redoc" if settings.debug else None,
        openapi_url="/openapi.json" if settings.debug else None,
        lifespan=lifespan,
    )

    # CORS middleware
    if settings.security.cors_enabled:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.security.cors_allow_origins,
            allow_credentials=settings.security.cors_allow_credentials,
            allow_methods=settings.security.cors_allow_methods,
            allow_headers=settings.security.cors_allow_headers,
        )

    # Custom middleware
    app.add_middleware(MetricsMiddleware)
    app.add_middleware(RequestLoggingMiddleware)

    # Exception handlers
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.exception(
            "unhandled_exception",
            path=request.url.path,
            method=request.method,
            error=str(exc),
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "message": str(exc) if settings.debug else "An unexpected error occurred",
            },
        )

    # Health check endpoint
    @app.get("/health", tags=["Health"])
    async def health_check() -> Dict[str, Any]:
        return {
            "status": "healthy",
            "version": settings.version,
            "environment": settings.environment,
        }

    @app.get("/health/detailed", tags=["Health"])
    async def detailed_health_check() -> Dict[str, Any]:
        # Add detailed checks here (DB, Redis, Qdrant, etc.)
        return {
            "status": "healthy",
            "version": settings.version,
            "environment": settings.environment,
            "components": {
                "database": "connected",
                "redis": "connected",
                "qdrant": "connected",
            },
        }

    # Metrics endpoint
    @app.get("/metrics", tags=["Monitoring"])
    async def metrics():
        return Response(content=generate_latest(), media_type="text/plain")

    # Include routers
    app.include_router(
        research.router,
        prefix=f"{settings.api_prefix}/research",
        tags=["Research"],
    )
    app.include_router(
        feedback.router,
        prefix=f"{settings.api_prefix}/feedback",
        tags=["Feedback"],
    )
    app.include_router(
        sources.router,
        prefix=f"{settings.api_prefix}/sources",
        tags=["Sources"],
    )

    return app


# Create app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "haystack_research.main:app",
        host=settings.server.host,
        port=settings.server.port,
        workers=settings.server.workers if not settings.debug else 1,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )