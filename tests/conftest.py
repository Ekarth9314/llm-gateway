from collections.abc import AsyncIterator

import httpx
import pytest
from pydantic import SecretStr

from gateway.api.health import CheckFn
from gateway.core.config import Settings
from gateway.main import create_app


async def ok_check() -> None:
    """No-op dependency check representing a healthy service."""


@pytest.fixture
def test_settings() -> Settings:
    # Ignore the developer's .env so tests never see real keys.
    return Settings(
        _env_file=None,
        environment="test",
        log_level="WARNING",
        readiness_check_timeout_seconds=0.1,
        gateway_api_keys=SecretStr("test-key, second-key"),
        default_provider="openai",
        openai_api_key=SecretStr("openai-secret"),
        openai_base_url="https://openai.test/v1",
        gemini_api_key=SecretStr(""),
        ollama_base_url="http://ollama.test",
    )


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
