import hmac
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from gateway.core.config import Settings
from gateway.core.errors import GatewayError

_bearer = HTTPBearer(auto_error=False, description="One of the keys in GATEWAY_API_KEYS")


async def require_api_key(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> None:
    """Reject callers without a valid gateway key. With no keys configured, reject everyone."""
    settings: Settings = request.app.state.settings
    allowed = settings.gateway_api_key_list
    if not allowed:
        raise GatewayError(
            401,
            "No gateway API keys are configured. Set GATEWAY_API_KEYS and restart the gateway.",
            error_type="authentication_error",
            code="gateway_keys_not_configured",
        )

    supplied = credentials.credentials.encode() if credentials else b""
    # Compare against every key so timing does not reveal which one matched.
    matches = [hmac.compare_digest(supplied, key.encode()) for key in allowed]
    if not any(matches):
        raise GatewayError(
            401,
            "Missing or invalid gateway API key.",
            error_type="authentication_error",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )
