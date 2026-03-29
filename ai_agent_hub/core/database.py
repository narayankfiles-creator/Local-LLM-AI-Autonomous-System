"""
Async SQLAlchemy engine & session factory for the AI Agent Hub.

Uses aiosqlite as the async driver for SQLite — zero external services needed.
"""

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from ai_agent_hub.core.config import settings


# ── Engine ───────────────────────────────────────────────────────────────────
engine = create_async_engine(
    settings.DATABASE_URL,
    echo=settings.DEBUG,          # SQL logging in debug mode
    connect_args={"check_same_thread": False},  # required for SQLite
)

# ── Session factory ──────────────────────────────────────────────────────────
async_session = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


# ── Base model ───────────────────────────────────────────────────────────────
class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""
    pass


# ── Helpers ──────────────────────────────────────────────────────────────────
async def init_db() -> None:
    """Create all tables if they don't already exist."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def shutdown_db() -> None:
    """Dispose of the engine's connection pool."""
    await engine.dispose()


async def get_session() -> AsyncSession:
    """FastAPI dependency — yields a scoped async session."""
    async with async_session() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
