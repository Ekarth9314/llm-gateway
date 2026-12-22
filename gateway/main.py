from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from redis.asyncio import Redis

from gateway.api.health import CheckFn
from gateway.api.health import router as health_router
from gateway.core.config import Settings, get_settings
from gateway.core.logging import configure_logging
from gateway.db.session import create_engine, create_session_factory, ping_database


def create_app(
    settings: Settings | None = None,
    *,
    check_postgres: CheckFn | None = None,
    check_redis: CheckFn | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application.

    Custom check callables may be injected for unit tests; otherwise real Postgres
    and Redis clients are managed in the app lifespan.
    """
    app_settings = settings or get_settings()
    configure_logging(app_settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = app_settings

        if check_postgres is not None and check_redis is not None:
            app.state.check_postgres = check_postgres
            app.state.check_redis = check_redis
            yield
            return

        engine = create_engine(app_settings)
        session_factory = create_session_factory(engine)
        redis_client: Redis = Redis.from_url(app_settings.redis_url, decode_responses=True)

        app.state.db_engine = engine
        app.state.db_session_factory = session_factory
        app.state.redis = redis_client

        async def _default_check_postgres() -> None:
            await ping_database(engine)

        async def _default_check_redis() -> None:
            await redis_client.ping()

        app.state.check_postgres = check_postgres or _default_check_postgres
        app.state.check_redis = check_redis or _default_check_redis

        try:
            yield
        finally:
            await redis_client.aclose()
            await engine.dispose()

    app = FastAPI(
        title=app_settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(health_router)
    return app


app = create_app()
