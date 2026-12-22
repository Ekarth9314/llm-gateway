from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine

from gateway.api.admin import dashboard_router
from gateway.api.admin import router as admin_router
from gateway.api.chat import router as chat_router
from gateway.api.health import CheckFn
from gateway.api.health import router as health_router
from gateway.cache.service import ResponseCache
from gateway.core.config import Settings, get_settings
from gateway.core.errors import register_error_handlers
from gateway.core.logging import configure_logging
from gateway.core.pipeline import ChatPipeline
from gateway.core.store import MemoryStore, RedisStore
from gateway.db.session import (
    create_engine,
    create_session_factory,
    create_tables,
    ping_database,
)
from gateway.limits.limiter import Limiter
from gateway.providers.registry import build_registry
from gateway.routing.router import ModelRouter, Target
from gateway.safety.scanner import SafetyScanner
from gateway.usage.pricing import PriceBook
from gateway.usage.recorder import UsageRecorder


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
        engine = create_engine(app_settings)
        redis: Redis | None = None
        if app_settings.redis_url:
            redis = Redis.from_url(app_settings.redis_url, decode_responses=True)

        async def ping_postgres() -> None:
            await ping_database(engine)

        async def ping_redis() -> None:
            if redis is not None:
                await redis.ping()

        app.state.settings = app_settings
        app.state.check_postgres = check_postgres or ping_postgres
        app.state.check_redis = check_redis or ping_redis
        timeout = httpx.Timeout(app_settings.provider_timeout_seconds, connect=10.0)
        try:
            await create_tables(engine)
            async with httpx.AsyncClient(
                timeout=timeout, transport=provider_transport
            ) as provider_client:
                _build_services(app, app_settings, engine, redis, provider_client)
                yield
        finally:
            if redis is not None:
                await redis.aclose()
            await engine.dispose()

    app = FastAPI(
        title=app_settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )
    register_error_handlers(app)
    app.include_router(health_router)
    app.include_router(chat_router)
    app.include_router(admin_router)
    app.include_router(dashboard_router)
    return app


def _build_services(
    app: FastAPI,
    settings: Settings,
    engine: AsyncEngine,
    redis: Redis | None,
    provider_client: httpx.AsyncClient,
) -> None:
    sessions = create_session_factory(engine)
    store = MemoryStore() if redis is None else RedisStore(redis)
    prices = PriceBook(settings.model_prices)
    registry = build_registry(settings, provider_client)
    limiter = Limiter(store, sessions, prices)
    embedder: Target | None = None
    if settings.cache_ttl_seconds and settings.semantic_cache_embedding_model:
        embedder = Target(*registry.resolve(settings.semantic_cache_embedding_model))

    app.state.db_session_factory = sessions
    app.state.providers = registry
    app.state.pipeline = ChatPipeline(
        limiter=limiter,
        scanner=SafetyScanner(settings.pii_mode, settings.blocked_terms),
        router=ModelRouter(
            registry,
            routes=settings.model_routes,
            max_retries=settings.max_retries,
            breaker_threshold=settings.breaker_threshold,
            breaker_cooldown_seconds=settings.breaker_cooldown_seconds,
        ),
        cache=ResponseCache(
            store,
            sessions,
            prices,
            ttl_seconds=settings.cache_ttl_seconds,
            embedder=embedder,
            similarity=settings.semantic_cache_similarity,
        ),
        recorder=UsageRecorder(sessions, prices, limiter),
    )


app = create_app()
