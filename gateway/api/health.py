import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Literal

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])

CheckFn = Callable[[], Awaitable[None]]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadinessChecks(BaseModel):
    postgres: Literal["ok", "error"]
    redis: Literal["ok", "error"]


class ReadinessResponse(BaseModel):
    status: Literal["ok", "degraded"]
    checks: ReadinessChecks


async def _run_check(name: str, check: CheckFn, timeout_seconds: float) -> Literal["ok", "error"]:
    """Run a single dependency probe with a timeout without leaking error details."""
    try:
        await asyncio.wait_for(check(), timeout=timeout_seconds)
        return "ok"
    except Exception:
        logger.warning("Readiness check failed for %s", name, exc_info=True)
        return "error"


@router.get("/health", response_model=HealthResponse, status_code=status.HTTP_200_OK)
async def health() -> HealthResponse:
    """Liveness probe: confirms the process can serve HTTP requests."""
    return HealthResponse(status="ok")


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadinessResponse}},
)
async def ready(request: Request) -> JSONResponse:
    """Readiness probe: confirms Postgres and Redis are reachable within the timeout."""
    timeout_seconds: float = request.app.state.settings.readiness_check_timeout_seconds
    postgres_check: CheckFn = request.app.state.check_postgres
    redis_check: CheckFn = request.app.state.check_redis

    pg_status, redis_status = await asyncio.gather(
        _run_check("postgres", postgres_check, timeout_seconds),
        _run_check("redis", redis_check, timeout_seconds),
    )

    all_ok = pg_status == "ok" and redis_status == "ok"
    payload = ReadinessResponse(
        status="ok" if all_ok else "degraded",
        checks=ReadinessChecks(postgres=pg_status, redis=redis_status),
    )
    http_status = status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=http_status, content=payload.model_dump())
