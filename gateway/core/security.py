import hashlib
import hmac
import logging
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from gateway.core.config import Settings
from gateway.core.errors import GatewayError
from gateway.db.models import ApiKey

logger = logging.getLogger(__name__)

_bearer = HTTPBearer(auto_error=False, description="A gateway key, or the admin key for /admin")
Credentials = Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]


@dataclass(frozen=True)
class Caller:
    """Who is making a request, and the limits that apply. None means no limit."""

    id: str
    name: str
    requests_per_minute: int | None = None
    tokens_per_minute: int | None = None
    monthly_budget_usd: float | None = None


def hash_key(key: str) -> str:
    # Keys are long and random, so a fast hash is enough: there is nothing to guess.
    return hashlib.sha256(key.encode()).hexdigest()


def _unauthorized(message: str, code: str) -> GatewayError:
    return GatewayError(
        401,
        message,
        error_type="authentication_error",
        code=code,
        headers={"WWW-Authenticate": "Bearer"},
    )


async def require_api_key(request: Request, credentials: Credentials) -> Caller:
    """Identify the caller from GATEWAY_API_KEYS or a key created in the dashboard."""
    settings: Settings = request.app.state.settings
    if credentials is None or not credentials.credentials:
        raise _unauthorized("Missing gateway API key.", "invalid_api_key")
    digest = hash_key(credentials.credentials)
    default_rpm = settings.default_requests_per_minute or None

    for number, key in enumerate(settings.gateway_api_key_list, start=1):
        if hmac.compare_digest(digest, hash_key(key)):
            return Caller(f"env:{digest[:16]}", f"env-{number}", requests_per_minute=default_rpm)

    try:
        async with request.app.state.db_session_factory() as session:
            row: ApiKey | None = await session.scalar(
                select(ApiKey).where(ApiKey.key_hash == digest, ApiKey.revoked_at.is_(None))
            )
    except (SQLAlchemyError, OSError) as exc:
        logger.error("API key lookup failed: %s", type(exc).__name__)
        raise GatewayError(
            503,
            "The gateway cannot check API keys right now.",
            error_type="server_error",
            code="database_unavailable",
        ) from exc
    if row is None:
        raise _unauthorized("Invalid gateway API key.", "invalid_api_key")
    return Caller(
        f"key:{row.id}",
        row.name,
        requests_per_minute=row.requests_per_minute or default_rpm,
        tokens_per_minute=row.tokens_per_minute,
        monthly_budget_usd=row.monthly_budget_usd,
    )


async def require_admin(request: Request, credentials: Credentials) -> None:
    """Allow only the holder of ADMIN_API_KEY. With none set, nobody is admin."""
    settings: Settings = request.app.state.settings
    admin_key = settings.admin_api_key.get_secret_value()
    if not admin_key:
        raise _unauthorized("Set ADMIN_API_KEY to use the admin API.", "admin_key_not_configured")
    supplied = credentials.credentials if credentials else ""
    if not hmac.compare_digest(hash_key(supplied), hash_key(admin_key)):
        raise _unauthorized("Missing or invalid admin key.", "invalid_admin_key")
