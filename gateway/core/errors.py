from enum import Enum

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response


class Recovery(Enum):
    """What the router may do after a provider error."""

    NONE = "none"  # The request itself is at fault; another provider would refuse it too.
    FALLBACK = "fallback"  # Go straight to the next model.
    RETRY = "retry"  # Try the same model again, then the next one.


class GatewayError(Exception):
    """An error returned to the caller in the OpenAI error format."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        error_type: str,
        code: str | None = None,
        param: str | None = None,
        headers: dict[str, str] | None = None,
        recovery: Recovery = Recovery.NONE,
        provider_down: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.code = code
        self.param = param
        self.headers = headers
        self.recovery = recovery
        self.provider_down = provider_down
        self.attempts = 0  # Provider calls made, filled in by the router.

    def to_body(self) -> dict[str, dict[str, str | None]]:
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "param": self.param,
                "code": self.code,
            }
        }


async def _handle_gateway_error(_request: Request, exc: Exception) -> Response:
    assert isinstance(exc, GatewayError)
    return JSONResponse(exc.to_body(), status_code=exc.status_code, headers=exc.headers)


async def _handle_validation_error(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, RequestValidationError)
    if not request.url.path.startswith(("/v1/", "/admin/")):
        return await request_validation_exception_handler(request, exc)

    # Report only where the problem is, never the submitted value: it may hold prompt text.
    first = exc.errors()[0]
    param = ".".join(str(part) for part in first["loc"] if part != "body") or None
    message = f"{param}: {first['msg']}" if param else str(first["msg"])
    error = GatewayError(400, message, error_type="invalid_request_error", param=param)
    return JSONResponse(error.to_body(), status_code=error.status_code)


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(GatewayError, _handle_gateway_error)
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
