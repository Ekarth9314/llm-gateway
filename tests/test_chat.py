import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from gateway.core.config import Settings
from tests.conftest import make_client, ok_check

AUTH = {"Authorization": "Bearer test-key"}
MESSAGES = [{"role": "user", "content": "private prompt"}]
CHAT = {"model": "some-model", "messages": MESSAGES}
Handler = Callable[[httpx.Request], httpx.Response]


async def call(
    settings: Settings,
    handler: Handler,
    *,
    method: str = "POST",
    path: str = "/v1/chat/completions",
    body: Any = CHAT,
    headers: dict[str, str] = AUTH,
) -> httpx.Response:
    async for client in make_client(
        settings,
        check_postgres=ok_check,
        check_redis=ok_check,
        provider_transport=httpx.MockTransport(handler),
    ):
        return await client.request(
            method, path, json=body if method == "POST" else None, headers=headers
        )
    raise AssertionError("client was not created")


def unreachable(_request: httpx.Request) -> httpx.Response:
    raise AssertionError("the provider should not be called")


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}])
async def test_rejects_missing_or_wrong_gateway_key(
    test_settings: Settings, headers: dict[str, str]
) -> None:
    response = await call(test_settings, unreachable, headers=headers)
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"


async def test_rejects_everyone_when_no_gateway_keys_are_set(test_settings: Settings) -> None:
    settings = test_settings.model_copy(update={"gateway_api_keys": SecretStr(" , ")})
    response = await call(settings, unreachable, headers={"Authorization": "Bearer "})
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "gateway_keys_not_configured"


async def test_forwards_body_and_swaps_in_the_provider_key(test_settings: Settings) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"id": "abc", "choices": []})

    body = {**CHAT, "model": "openai/some-model", "temperature": 0.2, "tools": [{"x": 1}]}
    response = await call(
        test_settings, handler, body=body, headers={"Authorization": "Bearer second-key"}
    )

    assert response.status_code == 200
    assert response.json() == {"id": "abc", "choices": []}
    assert str(seen[0].url) == "https://openai.test/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer openai-secret"
    assert json.loads(seen[0].content) == {**body, "model": "some-model"}


@pytest.mark.parametrize(
    ("model", "host", "forwarded"),
    [
        ("plain", "openai.test", "plain"),
        ("ollama/llama", "ollama.test", "llama"),
        ("ollama/hf.co/org/model", "ollama.test", "hf.co/org/model"),
        ("org/model", "openai.test", "org/model"),
    ],
)
async def test_model_prefix_selects_provider(
    test_settings: Settings, model: str, host: str, forwarded: str
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        sent = {"host": request.url.host, "model": json.loads(request.content)["model"]}
        return httpx.Response(200, json=sent)

    response = await call(test_settings, handler, body={**CHAT, "model": model})
    assert response.json() == {"host": host, "model": forwarded}


async def test_unconfigured_provider_is_a_clear_error(test_settings: Settings) -> None:
    response = await call(test_settings, unreachable, body={**CHAT, "model": "gemini/x"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "provider_not_configured"


async def test_invalid_request_uses_openai_error_without_echoing_input(
    test_settings: Settings,
) -> None:
    response = await call(test_settings, unreachable, body={"model": "m", "messages": "private"})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "messages"
    assert "private" not in response.text


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("upstream", "expected", "code"),
    [(401, 502, "provider_auth_failed"), (500, 502, "provider_unavailable"), (404, 404, "nope")],
)
async def test_maps_provider_errors(
    test_settings: Settings, stream: bool, upstream: int, expected: int, code: str
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(upstream, json={"error": {"message": "detail", "code": "nope"}})

    response = await call(test_settings, handler, body={**CHAT, "stream": stream})
    assert response.status_code == expected
    assert response.json()["error"]["code"] == code
    assert ("detail" in response.text) == (upstream == 404)


async def test_rate_limit_keeps_retry_after_and_reads_list_errors(test_settings: Settings) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json=[{"error": {"message": "slow down", "code": 429}}],
            headers={"Retry-After": "7"},
        )

    response = await call(test_settings, handler)
    assert response.status_code == 429
    assert response.headers["retry-after"] == "7"
    assert response.json()["error"]["message"] == "slow down"


@pytest.mark.parametrize(
    ("error", "status"), [(httpx.ReadTimeout("x"), 504), (httpx.ConnectError("x"), 502)]
)
async def test_maps_connection_failures(
    test_settings: Settings, error: httpx.HTTPError, status: int
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise error

    assert (await call(test_settings, handler)).status_code == status


class FakeStream(httpx.AsyncByteStream):
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'data: {"id": "1"}\n\n'
        if self.fail:
            raise httpx.ReadError("dropped")
        yield b"data: [DONE]\n\n"

    async def aclose(self) -> None:
        self.closed = True


async def test_streams_events_and_closes_provider(test_settings: Settings) -> None:
    stream = FakeStream()
    response = await call(
        test_settings,
        lambda _request: httpx.Response(200, stream=stream),
        body={**CHAT, "stream": True},
    )
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text == 'data: {"id": "1"}\n\ndata: [DONE]\n\n'
    assert stream.closed


async def test_dropped_stream_ends_with_an_error_event(test_settings: Settings) -> None:
    stream = FakeStream(fail=True)
    response = await call(
        test_settings,
        lambda _request: httpx.Response(200, stream=stream),
        body={**CHAT, "stream": True},
    )
    last_event = response.text.strip().split("\n\n")[-1]
    assert json.loads(last_event.removeprefix("data: "))["error"]["code"] == "provider_unavailable"
    assert "[DONE]" not in response.text
    assert stream.closed


async def test_models_are_prefixed_and_one_outage_is_tolerated(test_settings: Settings) -> None:
    settings = test_settings.model_copy(
        update={"gemini_api_key": SecretStr("g"), "gemini_base_url": "https://gemini.test"}
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "ollama.test":
            raise httpx.ConnectError("not running")
        model = "models/g1" if request.url.host == "gemini.test" else "o1"
        return httpx.Response(200, json={"data": [{"id": model, "object": "model"}]})

    response = await call(settings, handler, method="GET", path="/v1/models")
    assert response.status_code == 200
    assert [model["id"] for model in response.json()["data"]] == ["openai/o1", "gemini/g1"]


async def test_models_fails_when_no_provider_answers(test_settings: Settings) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    response = await call(test_settings, handler, method="GET", path="/v1/models")
    assert response.status_code == 502


def test_settings_do_not_print_keys(test_settings: Settings) -> None:
    assert "openai-secret" not in repr(test_settings)
    assert "test-key" not in repr(test_settings)
