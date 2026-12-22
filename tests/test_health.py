import asyncio
import json
import logging

import pytest

from gateway.core.config import Settings
from gateway.core.logging import JsonFormatter
from tests.conftest import make_client, ok_check


async def _fail_with_secret() -> None:
    raise RuntimeError("connection refused: postgresql://gateway:supersecret@db:5432")


async def _hang() -> None:
    await asyncio.sleep(5)


async def test_health_returns_200_even_when_dependencies_fail(test_settings: Settings) -> None:
    async for client in make_client(
        test_settings,
        check_postgres=_fail_with_secret,
        check_redis=_fail_with_secret,
    ):
        response = await client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


async def test_ready_returns_200_when_all_dependencies_are_ok(test_settings: Settings) -> None:
    async for client in make_client(
        test_settings,
        check_postgres=ok_check,
        check_redis=ok_check,
    ):
        response = await client.get("/ready")
        assert response.status_code == 200
        assert response.json() == {
            "status": "ok",
            "checks": {"postgres": "ok", "redis": "ok"},
        }


async def test_ready_returns_503_when_postgres_fails_without_leaking_error(
    test_settings: Settings,
) -> None:
    async for client in make_client(
        test_settings,
        check_postgres=_fail_with_secret,
        check_redis=ok_check,
    ):
        response = await client.get("/ready")
        assert response.status_code == 503
        assert response.json() == {
            "status": "degraded",
            "checks": {"postgres": "error", "redis": "ok"},
        }
        assert "supersecret" not in response.text


async def test_ready_returns_503_when_redis_fails(test_settings: Settings) -> None:
    async for client in make_client(
        test_settings,
        check_postgres=ok_check,
        check_redis=_fail_with_secret,
    ):
        response = await client.get("/ready")
        assert response.status_code == 503
        assert response.json() == {
            "status": "degraded",
            "checks": {"postgres": "ok", "redis": "error"},
        }


async def test_ready_returns_503_when_dependency_times_out(test_settings: Settings) -> None:
    async for client in make_client(
        test_settings,
        check_postgres=_hang,
        check_redis=ok_check,
    ):
        response = await client.get("/ready")
        assert response.status_code == 503
        assert response.json() == {
            "status": "degraded",
            "checks": {"postgres": "error", "redis": "ok"},
        }


def test_json_formatter_outputs_structured_json() -> None:
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="gateway.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="hello %s",
        args=("world",),
        exc_info=None,
    )
    parsed = json.loads(formatter.format(record))
    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "gateway.test"
    assert parsed["message"] == "hello world"
    assert "timestamp" in parsed


@pytest.mark.integration
async def test_ready_integration_against_live_services() -> None:
    # The services come from DATABASE_URL and REDIS_URL.
    settings = Settings(environment="test", log_level="WARNING")
    async for client in make_client(settings):
        response = await client.get("/ready")
        assert response.status_code == 200
        assert response.json() == {
            "status": "ok",
            "checks": {"postgres": "ok", "redis": "ok"},
        }
