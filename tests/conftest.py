import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from pydantic import SecretStr

from gateway.api.health import CheckFn
from gateway.core.config import Settings
from gateway.db.models import Base
from gateway.db.session import create_engine
from gateway.main import create_app

Handler = Callable[[httpx.Request], httpx.Response]

# Point this at an empty throwaway Postgres database to run every test there. Its gateway
# tables are deleted before each test.
TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "")


async def ok_check() -> None:
    """No-op dependency check representing a healthy service."""


@pytest.fixture
async def test_settings() -> Settings:
    # Ignore the developer's .env so tests never see real keys.
    settings = Settings(
        _env_file=None,
        environment="test",
        log_level="WARNING",
        database_url=TEST_DATABASE_URL or "sqlite+aiosqlite://",
        redis_url="",
        readiness_check_timeout_seconds=0.1,
        gateway_api_keys=SecretStr("test-key, second-key"),
        admin_api_key=SecretStr("admin-key"),
        default_provider="openai",
        openai_api_key=SecretStr("openai-secret"),
        openai_base_url="https://openai.test/v1",
        anthropic_api_key=SecretStr(""),
        gemini_api_key=SecretStr(""),
        ollama_base_url="http://ollama.test",
        max_retries=0,
    )
    if TEST_DATABASE_URL:
        engine = create_engine(settings)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()
    return settings


@asynccontextmanager
async def running_app(
    settings: Settings, handler: Handler | None = None, **changes: Any
) -> AsyncIterator[tuple[httpx.AsyncClient, FastAPI]]:
    """Run the app with a fake provider and with ``changes`` applied to the settings."""
    app = create_app(
        settings.model_copy(update=changes),
        check_postgres=ok_check,
        check_redis=ok_check,
        provider_transport=httpx.MockTransport(handler) if handler else None,
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client,
    ):
        yield client, app


async def make_client(
    settings: Settings,
    *,
    check_postgres: CheckFn | None = None,
    check_redis: CheckFn | None = None,
    provider_transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(
        settings,
        check_postgres=check_postgres,
        check_redis=check_redis,
        provider_transport=provider_transport,
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client,
    ):
        yield client
