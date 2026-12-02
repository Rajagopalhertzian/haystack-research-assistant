"""
Database connection management for Haystack Research Assistant.
Provides async connection pool and session management.
"""

import asyncio
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional

import asyncpg
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from haystack_research.config import Settings, get_settings_instance


class Base(DeclarativeBase):
    """Base class for SQLAlchemy models."""
    pass


class DatabaseManager:
    """Manages database connections and sessions."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings_instance()
        self._engine: Optional[AsyncEngine] = None
        self._session_factory: Optional[async_sessionmaker[AsyncSession]] = None
        self._pool: Optional[asyncpg.Pool] = None

    @property
    def engine(self) -> AsyncEngine:
        """Get or create SQLAlchemy async engine."""
        if self._engine is None:
            # Convert postgresql:// to postgresql+asyncpg://
            db_url = str(self.settings.database.url)
            if db_url.startswith("postgresql://"):
                db_url = db_url.replace("postgresql://", "postgresql+asyncpg://", 1)

            self._engine = create_async_engine(
                db_url,
                pool_size=self.settings.database.pool_size,
                max_overflow=self.settings.database.max_overflow,
                pool_timeout=self.settings.database.pool_timeout,
                pool_recycle=self.settings.database.pool_recycle,
                echo=self.settings.database.echo,
                future=True,
            )
        return self._engine

    @property
    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        """Get or create session factory."""
        if self._session_factory is None:
            self._session_factory = async_sessionmaker(
                self.engine,
                class_=AsyncSession,
                expire_on_commit=False,
                autoflush=False,
            )
        return self._session_factory

    async def get_pool(self) -> asyncpg.Pool:
        """Get or create asyncpg pool for raw queries."""
        if self._pool is None:
            # Extract connection parameters from URL
            url = str(self.settings.database.url)
            # postgresql://user:pass@host:port/db
            import re
            match = re.match(
                r"postgresql://([^:]+):([^@]+)@([^:]+):(\d+)/(.+)",
                url
            )
            if match:
                user, password, host, port, database = match.groups()
                self._pool = await asyncpg.create_pool(
                    user=user,
                    password=password,
                    host=host,
                    port=int(port),
                    database=database,
                    min_size=5,
                    max_size=self.settings.database.pool_size,
                    command_timeout=60,
                )
            else:
                raise ValueError(f"Invalid database URL format: {url}")
        return self._pool

    @asynccontextmanager
    async def session(self) -> AsyncGenerator[AsyncSession, None]:
        """Get a database session."""
        async with self.session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise
            finally:
                await session.close()

    @asynccontextmanager
    async def transaction(self) -> AsyncGenerator[AsyncSession, None]:
        """Get a database session with explicit transaction."""
        async with self.session_factory() as session:
            async with session.begin():
                try:
                    yield session
                except Exception:
                    await session.rollback()
                    raise

    async def close(self) -> None:
        """Close all connections."""
        if self._engine:
            await self._engine.dispose()
            self._engine = None
        if self._pool:
            await self._pool.close()
            self._pool = None
        self._session_factory = None

    async def health_check(self) -> bool:
        """Check database connectivity."""
        try:
            pool = await self.get_pool()
            async with pool.acquire() as conn:
                await conn.fetchval("SELECT 1")
            return True
        except Exception:
            return False


# Global database manager instance
_db_manager: Optional[DatabaseManager] = None


def get_db_manager(settings: Optional[Settings] = None) -> DatabaseManager:
    """Get or create global database manager instance."""
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager(settings)
    return _db_manager


async def init_db() -> None:
    """Initialize database (create tables)."""
    from haystack_research.models import paper, job, feedback  # noqa

    manager = get_db_manager()
    async with manager.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def close_db() -> None:
    """Close database connections."""
    global _db_manager
    if _db_manager:
        await _db_manager.close()
        _db_manager = None


# Dependency for FastAPI
async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency for database session."""
    manager = get_db_manager()
    async with manager.session() as session:
        yield session


async def get_db_pool() -> asyncpg.Pool:
    """FastAPI dependency for asyncpg pool."""
    manager = get_db_manager()
    return await manager.get_pool()