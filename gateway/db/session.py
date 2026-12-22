from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from gateway.core.config import Settings


def create_engine(settings: Settings) -> AsyncEngine:
    """Create the SQLAlchemy async engine with pool_pre_ping enabled."""
    return create_async_engine(
        settings.database_url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_pre_ping=True,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async session factory bound to the given engine."""
    return async_sessionmaker(engine, expire_on_commit=False)


async def ping_database(engine: AsyncEngine) -> None:
    """Verify Postgres connectivity with a lightweight SELECT 1 query."""
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))
