import secrets
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import ColumnElement, case, func, select

from gateway.core.config import Settings
from gateway.core.errors import GatewayError
from gateway.core.pipeline import ChatPipeline
from gateway.core.security import hash_key, require_admin
from gateway.db.models import ApiKey, RequestLog
from gateway.providers.registry import ProviderRegistry

HOUR = 3600
DAY = 24 * HOUR
DASHBOARD_FILE = Path(__file__).parent.parent / "dashboard" / "index.html"
DASHBOARD_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])
dashboard_router = APIRouter(include_in_schema=False)


class NewKey(BaseModel):
    """Leave a limit out for no limit, or for the default number of requests per minute."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)
    requests_per_minute: int | None = Field(default=None, ge=1, le=1_000_000)
    tokens_per_minute: int | None = Field(default=None, ge=1, le=2_000_000_000)
    monthly_budget_usd: float | None = Field(default=None, gt=0, allow_inf_nan=False)


@dashboard_router.get("/dashboard")
async def dashboard() -> HTMLResponse:
    """Serve the dashboard page. It holds no data; it asks for the admin key."""
    return HTMLResponse(DASHBOARD_FILE.read_text(encoding="utf-8"), headers=DASHBOARD_HEADERS)


@router.get("/usage")
async def usage(request: Request, days: int = Query(default=7, ge=1, le=90)) -> dict[str, Any]:
    """Summarize usage by time, model, and key. Days are UTC days, ending with today."""
    now = int(time.time())
    size = HOUR if days == 1 else DAY
    start = now - now % size - (days * DAY // size - 1) * size
    bucket = RequestLog.created_at - RequestLog.created_at % size
    in_range = RequestLog.created_at >= start

    async with request.app.state.db_session_factory() as session:
        totals = (await session.execute(select(*_metrics()).where(in_range))).one()
        by_time = await session.execute(
            select(bucket.label("start"), *_metrics()).where(in_range).group_by(bucket)
        )
        by_model = await session.execute(
            select(RequestLog.model.label("name"), *_metrics())
            .where(in_range, RequestLog.model.is_not(None))
            .group_by(RequestLog.model)
            .order_by(func.count().desc())
            .limit(50)
        )
        by_key = await session.execute(
            select(func.max(RequestLog.caller_name).label("name"), *_metrics())
            .where(in_range)
            .group_by(RequestLog.caller_id)
            .order_by(func.count().desc())
            .limit(50)
        )
        found = {row.start: dict(row._mapping) for row in by_time}

    empty = {name: 0 for name in totals._mapping}
    return {
        "bucket_seconds": size,
        "totals": dict(totals._mapping),
        "series": [found.get(t, {"start": t, **empty}) for t in range(start, now + 1, size)],
        "by_model": [dict(row._mapping) for row in by_model],
        "by_key": [dict(row._mapping) for row in by_key],
    }


@router.get("/requests")
async def recent_requests(
    request: Request, limit: int = Query(default=50, ge=1, le=500)
) -> list[dict[str, Any]]:
    """List the latest requests, newest first."""
    columns = [column for column in RequestLog.__table__.columns if column.name != "caller_id"]
    async with request.app.state.db_session_factory() as session:
        rows = await session.execute(select(*columns).order_by(RequestLog.id.desc()).limit(limit))
        return [dict(row._mapping) for row in rows]


@router.get("/status")
async def status(request: Request) -> dict[str, Any]:
    """Show which providers and features are on."""
    settings: Settings = request.app.state.settings
    pipeline: ChatPipeline = request.app.state.pipeline
    registry: ProviderRegistry = request.app.state.providers
    return {
        "providers": [provider.name for provider in registry.providers],
        "paused_models": pipeline.router.paused_models,
        "routes": settings.model_routes,
        "exact_cache": settings.cache_ttl_seconds > 0,
        "semantic_cache": settings.cache_ttl_seconds > 0
        and bool(settings.semantic_cache_embedding_model),
        "pii_mode": settings.pii_mode,
        "blocked_terms": len(settings.blocked_terms),
        "default_requests_per_minute": settings.default_requests_per_minute or None,
    }


@router.get("/keys")
async def list_keys(request: Request) -> list[dict[str, Any]]:
    """List the keys created here, without their values."""
    async with request.app.state.db_session_factory() as session:
        rows = await session.scalars(select(ApiKey).order_by(ApiKey.id.desc()))
        return [_describe(row) for row in rows]


@router.post("/keys", status_code=201)
async def create_key(new: NewKey, request: Request) -> dict[str, Any]:
    """Create a key. Its value is in this reply only; the database keeps just a hash."""
    value = f"gw-{secrets.token_urlsafe(32)}"
    row = ApiKey(
        **new.model_dump(),
        key_hash=hash_key(value),
        hint=f"{value[:6]}...{value[-4:]}",
        created_at=int(time.time()),
    )
    async with request.app.state.db_session_factory() as session:
        session.add(row)
        await session.commit()
    return {**_describe(row), "key": value}


@router.delete("/keys/{key_id}")
async def revoke_key(key_id: int, request: Request) -> dict[str, Any]:
    """Stop a key from working. Its usage history stays."""
    async with request.app.state.db_session_factory() as session:
        row: ApiKey | None = await session.get(ApiKey, key_id)
        if row is None:
            raise GatewayError(404, "No such key.", error_type="invalid_request_error")
        row.revoked_at = row.revoked_at or int(time.time())
        await session.commit()
        return _describe(row)


def _metrics() -> list[ColumnElement[Any]]:
    def count_if(condition: ColumnElement[bool]) -> ColumnElement[int]:
        return func.coalesce(func.sum(case((condition, 1), else_=0)), 0)

    def total(column: Any) -> ColumnElement[Any]:
        return func.coalesce(func.sum(column), 0)

    return [
        func.count().label("requests"),
        count_if(RequestLog.error.is_not(None)).label("errors"),
        count_if(RequestLog.cache.is_not(None)).label("cache_hits"),
        total(RequestLog.prompt_tokens).label("prompt_tokens"),
        total(RequestLog.completion_tokens).label("completion_tokens"),
        total(RequestLog.cost_usd).label("cost_usd"),
        count_if(RequestLog.cost_usd.is_(None)).label("unpriced"),
        func.coalesce(func.avg(RequestLog.latency_ms), 0).label("average_latency_ms"),
    ]


def _describe(row: ApiKey) -> dict[str, Any]:
    return {
        "id": row.id,
        "name": row.name,
        "hint": row.hint,
        "requests_per_minute": row.requests_per_minute,
        "tokens_per_minute": row.tokens_per_minute,
        "monthly_budget_usd": row.monthly_budget_usd,
        "created_at": row.created_at,
        "revoked_at": row.revoked_at,
    }
