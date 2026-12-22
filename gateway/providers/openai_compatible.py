import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

from gateway.core.errors import GatewayError, Recovery

logger = logging.getLogger(__name__)

MODEL_LIST_TIMEOUT_SECONDS = 10.0
EMBEDDING_TIMEOUT_SECONDS = 10.0


class OpenAICompatibleProvider:
    """Adapter for any provider that exposes the OpenAI chat completions API."""

    def __init__(
        self, name: str, *, base_url: str, api_key: str = "", client: httpx.AsyncClient
    ) -> None:
        self._name = name
        self._base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client

    @property
    def name(self) -> str:
        return self._name

    async def chat(self, body: dict[str, Any]) -> dict[str, Any]:
        request = self._client.build_request(
            "POST", f"{self._base_url}/chat/completions", json=body, headers=self._headers
        )
        return await self._send_json(request)

    async def open_chat_stream(self, body: dict[str, Any]) -> "OpenAICompatibleStream":
        request = self._client.build_request(
            "POST", f"{self._base_url}/chat/completions", json=body, headers=self._headers
        )
        try:
            response = await self._client.send(request, stream=True)
            if not response.is_success:
                try:
                    await response.aread()
                finally:
                    await response.aclose()
        except httpx.HTTPError as exc:
            raise self._transport_error(exc) from exc
        if not response.is_success:
            raise self._status_error(response)
        return OpenAICompatibleStream(self, response)

    async def embed(self, model: str, text: str) -> tuple[list[float], int]:
        request = self._client.build_request(
            "POST",
            f"{self._base_url}/embeddings",
            json={"model": model, "input": text},
            headers=self._headers,
            timeout=EMBEDDING_TIMEOUT_SECONDS,
        )
        payload = await self._send_json(request)
        try:
            embedding = [float(value) for value in payload["data"][0]["embedding"]]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise self._unavailable("returned an embedding the gateway could not read") from exc
        usage = payload.get("usage")
        tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        return embedding, tokens or 0

    async def list_models(self) -> list[dict[str, Any]]:
        request = self._client.build_request(
            "GET",
            f"{self._base_url}/models",
            headers=self._headers,
            timeout=MODEL_LIST_TIMEOUT_SECONDS,
        )
        data = (await self._send_json(request)).get("data")
        # Ollama returns null rather than an empty list when no models are installed.
        return [m for m in data or [] if isinstance(m, dict) and isinstance(m.get("id"), str)]

    async def _send_json(self, request: httpx.Request) -> dict[str, Any]:
        try:
            response = await self._client.send(request)
        except httpx.HTTPError as exc:
            raise self._transport_error(exc) from exc
        if not response.is_success:
            raise self._status_error(response)
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            raise self._unavailable("returned a response the gateway could not read")
        return payload

    def _transport_error(self, exc: httpx.HTTPError) -> GatewayError:
        logger.warning("Provider %s request failed: %s", self._name, type(exc).__name__)
        if isinstance(exc, httpx.TimeoutException):
            return GatewayError(
                504,
                f"Provider '{self._name}' timed out.",
                error_type="provider_error",
                code="provider_timeout",
                # Not retried: another long wait, and the provider may bill both attempts.
                recovery=Recovery.FALLBACK,
                provider_down=True,
            )
        return self._unavailable("could not be reached")

    def _unavailable(self, problem: str) -> GatewayError:
        return GatewayError(
            502,
            f"Provider '{self._name}' {problem}.",
            error_type="provider_error",
            code="provider_unavailable",
            recovery=Recovery.RETRY,
            provider_down=True,
        )

    def _status_error(self, response: httpx.Response) -> GatewayError:
        status = response.status_code
        logger.warning("Provider %s returned HTTP %s", self._name, status)

        # A 401 here is about the gateway's provider key, not the caller's gateway key.
        if status in (401, 403):
            return GatewayError(
                502,
                f"Provider '{self._name}' rejected the gateway's credentials.",
                error_type="provider_error",
                code="provider_auth_failed",
                recovery=Recovery.FALLBACK,
            )
        if not 400 <= status < 500:
            return self._unavailable(f"returned HTTP {status}")

        detail = _error_detail(response)
        retry_after = response.headers.get("retry-after")
        return GatewayError(
            status,
            _text(detail.get("message")) or f"Provider '{self._name}' returned HTTP {status}.",
            error_type=_text(detail.get("type"))
            or ("rate_limit_error" if status == 429 else "invalid_request_error"),
            code=_text(detail.get("code")),
            param=_text(detail.get("param")),
            headers={"Retry-After": retry_after} if retry_after else None,
            recovery=Recovery.RETRY if status == 429 else Recovery.NONE,
        )


class OpenAICompatibleStream:
    """Relays a provider's server-sent events unchanged."""

    def __init__(self, provider: OpenAICompatibleProvider, response: httpx.Response) -> None:
        self._provider = provider
        self._response = response

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._response.aiter_bytes():
                yield chunk
        except httpx.HTTPError as exc:
            # The 200 status is already sent, so the failure has to travel as an event.
            error = self._provider._transport_error(exc)
            yield f"\n\ndata: {json.dumps(error.to_body())}\n\n".encode()

    async def aclose(self) -> None:
        await self._response.aclose()


def _error_detail(response: httpx.Response) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError:
        return {}
    # Gemini wraps the error object in a one-item list.
    if isinstance(payload, list) and payload:
        payload = payload[0]
    detail = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(detail, str):
        return {"message": detail}
    return detail if isinstance(detail, dict) else {}


def _text(value: object) -> str | None:
    return None if value is None else str(value)
