from collections.abc import AsyncIterator

import httpx
import pytest

from gateway.api.health import CheckFn
from gateway.core.config import Settings
from gateway.main import create_app


async def ok_check() -> None:
    """No-op dependency check representing a healthy service."""


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        environment="test",
        log_level="WARNING",
        readiness_check_timeout_seconds=0.1,
    )


async def make_client(
    settings: Settings,
    *,
    check_postgres: CheckFn | None = None,
    check_redis: CheckFn | None = None,
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(
        settings,
        check_postgres=check_postgres,
        check_redis=check_redis,
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client,
    ):
        yield client
