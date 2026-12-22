from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from redis.asyncio import Redis

from gateway.api.chat import router as chat_router
from gateway.api.health import CheckFn
from gateway.api.health import router as health_router
from gateway.core.config import Settings, get_settings
from gateway.core.errors import register_error_handlers
from gateway.core.logging import configure_logging
from gateway.db.session import create_engine, create_session_factory, ping_database
from gateway.providers.registry import build_registry


def create_app(
    settings: Settings | None = None,
    *,
    check_postgres: CheckFn | None = None,
    check_redis: CheckFn | None = None,
    provider_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application.

    Custom check callables and a provider HTTP transport may be injected for unit tests;
    otherwise real clients are managed in the app lifespan.
    """
    app_settings = settings or get_settings()
    configure_logging(app_settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = app_settings
        timeout = httpx.Timeout(app_settings.provider_timeout_seconds, connect=10.0)
        async with (
            httpx.AsyncClient(timeout=timeout, transport=provider_transport) as provider_client,
            dependency_checks(app),
        ):
            app.state.providers = build_registry(app_settings, provider_client)
            yield

    @asynccontextmanager
    async def dependency_checks(app: FastAPI) -> AsyncIterator[None]:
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
    register_error_handlers(app)
    app.include_router(health_router)
    app.include_router(chat_router)
    return app


app = create_app()
