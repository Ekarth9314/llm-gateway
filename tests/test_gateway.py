"""Tests of limits, usage, routing, caching, safety, and the admin API, through HTTP."""

import json
from collections.abc import AsyncIterator
from typing import Any

import fakeredis
import httpx
import pytest
from pydantic import SecretStr, ValidationError

from gateway.core.config import Settings
from gateway.core.store import MemoryStore, RedisStore, Store
from gateway.routing import router as routing
from gateway.routing.router import CircuitBreaker
from gateway.safety.scanner import redact
from gateway.usage.pricing import PriceBook
from gateway.usage.tokens import Usage, read_usage
from tests.conftest import running_app

AUTH = {"Authorization": "Bearer test-key"}
ADMIN = {"Authorization": "Bearer admin-key"}
CHAT_URL = "/v1/chat/completions"
USAGE = {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}


def chat(model: str = "gpt-4o", text: str = "hello", **extra: Any) -> dict[str, Any]:
    return {"model": model, "messages": [{"role": "user", "content": text}], **extra}


def reply(text: str = "hi") -> httpx.Response:
    message = {"role": "assistant", "content": text}
    return httpx.Response(200, json={"choices": [{"message": message}], "usage": USAGE})


def sse(*events: object) -> bytes:
    return b"".join(
        b"data: " + (e if isinstance(e, bytes) else json.dumps(e).encode()) + b"\n\n"
        for e in events
    )


async def last_request(client: httpx.AsyncClient) -> dict[str, Any]:
    rows = (await client.get("/admin/requests", headers=ADMIN)).json()
    return dict(rows[0])


# --- Usage and cost


async def test_records_tokens_and_cost_without_prompt_text(test_settings: Settings) -> None:
    async with running_app(test_settings, lambda _r: reply("answer")) as (client, _):
        response = await client.post(CHAT_URL, json=chat(text="private words"), headers=AUTH)
        assert response.headers["x-gateway-model"] == "openai/gpt-4o"
        listing = await client.get("/admin/requests", headers=ADMIN)
        row = listing.json()[0]
        assert (row["prompt_tokens"], row["completion_tokens"]) == (1000, 500)
        assert row["cost_usd"] == pytest.approx((1000 * 2.5 + 500 * 10) / 1e6)
        assert row["caller_name"] == "env-1"
        assert "private words" not in listing.text and "answer" not in listing.text


async def test_unknown_price_is_reported_as_unknown_not_free(test_settings: Settings) -> None:
    async with running_app(test_settings, lambda _r: reply()) as (client, _):
        await client.post(CHAT_URL, json=chat("mystery"), headers=AUTH)
        assert (await last_request(client))["cost_usd"] is None
        usage = (await client.get("/admin/usage", headers=ADMIN)).json()
        assert usage["totals"]["unpriced"] == 1


def test_thinking_tokens_missing_from_the_reply_count_are_included() -> None:
    gemini = read_usage({"prompt_tokens": 25, "completion_tokens": 2, "total_tokens": 1215})
    assert gemini == Usage(prompt_tokens=25, completion_tokens=1190)
    assert read_usage(USAGE) == Usage(prompt_tokens=1000, completion_tokens=500)


def test_price_book_uses_cached_and_long_context_rates() -> None:
    prices = PriceBook({})
    usage = Usage(prompt_tokens=1000, cached_tokens=400, completion_tokens=100)
    assert prices.cost("openai/gpt-5.5", usage) == pytest.approx(
        (600 * 5 + 400 * 0.5 + 100 * 30) / 1e6
    )
    long = Usage(prompt_tokens=272_001, completion_tokens=100)
    assert prices.cost("openai/gpt-5.5", long) == pytest.approx((272_001 * 10 + 100 * 45) / 1e6)
    assert prices.cost("ollama/anything", usage) == 0


@pytest.mark.parametrize("asked", [False, True])
async def test_stream_usage_is_counted_and_shown_only_if_asked(
    test_settings: Settings, asked: bool
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream_options"]["include_usage"] is True
        words = {"choices": [{"delta": {"content": "hi"}}]}
        body = sse(words, {"choices": [], "usage": USAGE}, b"[DONE]").replace(b"\n", b"\r\n")
        return httpx.Response(200, content=body)

    body = chat(stream=True)
    if asked:
        body["stream_options"] = {"include_usage": True}
    async with running_app(test_settings, handler) as (client, _):
        response = await client.post(CHAT_URL, json=body, headers=AUTH)
        assert ("prompt_tokens" in response.text) == asked
        assert response.text.endswith("data: [DONE]\n\n")
        row = await last_request(client)
        assert (row["prompt_tokens"], row["tokens_estimated"], row["error"]) == (1000, False, None)


async def test_cut_off_stream_is_estimated_flagged_and_not_cached(test_settings: Settings) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, content=sse({"choices": [{"delta": {"content": "x" * 40}}]}))

    async with running_app(test_settings, handler, cache_ttl_seconds=60) as (client, _):
        for _attempt in range(2):
            await client.post(CHAT_URL, json=chat(text="y" * 80, stream=True), headers=AUTH)
        row = await last_request(client)
        assert (row["prompt_tokens"], row["completion_tokens"]) == (20, 10)
        assert row["tokens_estimated"] and row["error"] == "stream_incomplete"
        assert calls == 2


# --- Keys and limits


async def new_key(client: httpx.AsyncClient, **limits: Any) -> dict[str, Any]:
    response = await client.post("/admin/keys", json={"name": "app", **limits}, headers=ADMIN)
    assert response.status_code == 201
    return dict(response.json())


async def test_key_lifecycle(test_settings: Settings) -> None:
    async with running_app(test_settings, lambda _r: reply()) as (client, _):
        key = await new_key(client)
        auth = {"Authorization": f"Bearer {key['key']}"}
        assert (await client.post(CHAT_URL, json=chat(), headers=auth)).status_code == 200
        listing = await client.get("/admin/keys", headers=ADMIN)
        assert key["key"] not in listing.text and "key_hash" not in listing.text

        await client.delete(f"/admin/keys/{key['id']}", headers=ADMIN)
        assert (await client.post(CHAT_URL, json=chat(), headers=auth)).status_code == 401
        assert (await client.delete("/admin/keys/999", headers=ADMIN)).status_code == 404


async def test_request_limit_is_per_key(test_settings: Settings) -> None:
    async with running_app(test_settings, lambda _r: reply(), default_requests_per_minute=2) as (
        client,
        app,
    ):
        app.state.pipeline.limiter._add = _fixed_window(app.state.pipeline.limiter)
        statuses = [
            (await client.post(CHAT_URL, json=chat(), headers=AUTH)).status_code for _ in range(3)
        ]
        assert statuses == [200, 200, 429]
        other = await client.post(
            CHAT_URL, json=chat(), headers={"Authorization": "Bearer second-key"}
        )
        assert other.status_code == 200


def _fixed_window(limiter: Any) -> Any:
    """Ignore the clock, so a test that crosses a minute boundary still counts correctly."""

    async def add(kind: str, caller: Any, amount: int) -> int:
        return int(await limiter._store.add(f"{kind}:{caller.id}", amount, 60))

    return add


async def test_token_limit_blocks_after_it_is_used(test_settings: Settings) -> None:
    async with running_app(test_settings, lambda _r: reply()) as (client, app):
        app.state.pipeline.limiter._add = _fixed_window(app.state.pipeline.limiter)
        key = await new_key(client, tokens_per_minute=1500)
        auth = {"Authorization": f"Bearer {key['key']}"}
        assert (await client.post(CHAT_URL, json=chat(), headers=auth)).status_code == 200
        blocked = await client.post(CHAT_URL, json=chat(), headers=auth)
        assert blocked.status_code == 429
        assert 1 <= int(blocked.headers["retry-after"]) <= 60


async def test_budget_blocks_after_it_is_spent_and_needs_prices(test_settings: Settings) -> None:
    async with running_app(test_settings, lambda _r: reply()) as (client, _):
        key = await new_key(client, monthly_budget_usd=0.007)  # One request costs $0.0075.
        auth = {"Authorization": f"Bearer {key['key']}"}
        unpriced = await client.post(CHAT_URL, json=chat("mystery"), headers=auth)
        assert unpriced.json()["error"]["code"] == "model_price_unknown"
        assert (await client.post(CHAT_URL, json=chat(), headers=auth)).status_code == 200
        blocked = await client.post(CHAT_URL, json=chat(), headers=auth)
        assert blocked.status_code == 429
        assert blocked.json()["error"]["code"] == "budget_exceeded"


@pytest.fixture(params=["memory", "redis"])
async def store(request: pytest.FixtureRequest) -> AsyncIterator[Store]:
    if request.param == "memory":
        yield MemoryStore()
        return
    client = fakeredis.FakeAsyncRedis(decode_responses=True)
    yield RedisStore(client)
    await client.aclose()


async def test_stores_behave_alike(store: Store) -> None:
    assert await store.add("n", 2, 60) == 2
    assert await store.add("n", 3, 60) == 5
    assert await store.get("missing") is None
    await store.set("k", "värde", 60)
    assert await store.get("k") == "värde"


# --- Routing


@pytest.fixture
def no_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(routing, "BASE_DELAY_SECONDS", 0.0)


@pytest.mark.usefixtures("no_delay")
@pytest.mark.parametrize("stream", [False, True])
async def test_retries_then_falls_back(test_settings: Settings, stream: bool) -> None:
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == "openai.test":
            return httpx.Response(500)
        return httpx.Response(200, content=sse(b"[DONE]")) if stream else reply()

    routes = {"smart": ["openai/gpt-4o", "ollama/llama"]}
    async with running_app(test_settings, handler, model_routes=routes, max_retries=1) as (
        client,
        _,
    ):
        response = await client.post(CHAT_URL, json=chat("smart", stream=stream), headers=AUTH)
        assert response.status_code == 200
        assert response.headers["x-gateway-model"] == "ollama/llama"
        assert hosts == ["openai.test", "openai.test", "ollama.test"]
        row = await last_request(client)
        assert (row["requested_model"], row["model"], row["attempts"]) == (
            "smart",
            "ollama/llama",
            3,
        )


@pytest.mark.usefixtures("no_delay")
@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (httpx.Response(400, json={"error": {"message": "bad"}}), 1),
        (httpx.Response(401), 1),
        (httpx.Response(429, headers={"Retry-After": "60"}), 1),
        (httpx.Response(429), 3),
        (httpx.ReadTimeout("slow"), 1),
        (httpx.ConnectError("down"), 3),
    ],
)
async def test_retries_only_what_can_recover(
    test_settings: Settings, failure: httpx.Response | Exception, expected: int
) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if isinstance(failure, Exception):
            raise failure
        return httpx.Response(failure.status_code, content=failure.content, headers=failure.headers)

    async with running_app(test_settings, handler, max_retries=2) as (client, _):
        assert (await client.post(CHAT_URL, json=chat(), headers=AUTH)).status_code >= 400
        assert calls == expected
        assert (await last_request(client))["attempts"] == expected


async def test_failing_model_is_paused(test_settings: Settings) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    async with running_app(test_settings, handler, breaker_threshold=2) as (client, _):
        codes = [
            (await client.post(CHAT_URL, json=chat(), headers=AUTH)).json()["error"]["code"]
            for _ in range(3)
        ]
        assert codes == ["provider_unavailable", "provider_unavailable", "model_paused"]
        assert calls == 2
        status = (await client.get("/admin/status", headers=ADMIN)).json()
        assert status["paused_models"] == ["openai/gpt-4o"]


async def test_one_failing_model_does_not_pause_the_others(test_settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503) if json.loads(request.content)["model"] == "busy" else reply()

    async with running_app(test_settings, handler, breaker_threshold=1) as (client, _):
        for model, status in (("busy", 502), ("busy", 503), ("fine", 200)):
            response = await client.post(CHAT_URL, json=chat(model), headers=AUTH)
            assert response.status_code == status


def test_breaker_lets_one_test_request_through(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 100.0
    monkeypatch.setattr("gateway.routing.router.time.monotonic", lambda: now)
    breaker = CircuitBreaker(threshold=1, cooldown_seconds=30)
    breaker.record_failure()
    assert not breaker.allow()
    now = 131.0
    assert [breaker.allow(), breaker.allow()] == [True, False]


def test_empty_route_is_rejected() -> None:
    with pytest.raises(ValidationError, match="at least one model"):
        Settings(_env_file=None, model_routes={"smart": []})


# --- Caching


@pytest.mark.parametrize("stream", [False, True])
async def test_exact_cache_is_private_to_a_key_and_can_be_skipped(
    test_settings: Settings, stream: bool
) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if stream:
            return httpx.Response(200, content=sse({"choices": [{"delta": {}}]}, b"[DONE]"))
        return reply(str(calls))

    async with running_app(test_settings, handler, cache_ttl_seconds=60) as (client, _):

        async def send(headers: dict[str, str] = AUTH, **changes: Any) -> httpx.Response:
            return await client.post(CHAT_URL, json=chat(stream=stream, **changes), headers=headers)

        first, second = await send(), await send()
        assert first.text == second.text
        assert first.headers["content-type"] == second.headers["content-type"]
        assert second.headers["x-gateway-cache"] == "exact"
        row = await last_request(client)
        assert (row["cache"], row["cost_usd"], calls) == ("exact", 0, 1)

        await send(temperature=1)
        await send({"Authorization": "Bearer second-key"})
        await send({**AUTH, "Cache-Control": "no-cache"})
        assert calls == 4


VECTORS = {"capital of France?": [1.0, 0.0], "France's capital?": [0.99, 0.05], "2+2?": [0.0, 1.0]}


async def test_semantic_cache_matches_similar_questions_only(test_settings: Settings) -> None:
    chats = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal chats
        body = json.loads(request.content)
        if request.url.path.endswith("/embeddings"):
            data = [{"embedding": VECTORS[body["input"]]}]
            return httpx.Response(200, json={"data": data, "usage": {"prompt_tokens": 1000}})
        chats += 1
        return reply(f"answer {chats}")

    async with running_app(
        test_settings,
        handler,
        cache_ttl_seconds=60,
        semantic_cache_embedding_model="openai/text-embedding-3-small",
    ) as (client, _):

        async def ask(text: str, headers: dict[str, str] = AUTH, **extra: Any) -> str:
            response = await client.post(CHAT_URL, json=chat(text=text, **extra), headers=headers)
            assert response.status_code == 200
            return response.headers["x-gateway-cache"]

        assert await ask("capital of France?") == "miss"
        assert await ask("France's capital?") == "semantic"
        assert (await last_request(client))["cost_usd"] == pytest.approx(0.00002)
        assert await ask("2+2?") == "miss"
        assert await ask("France's capital?", temperature=0.5) == "miss"
        assert await ask("France's capital?", {"Authorization": "Bearer second-key"}) == "miss"


async def test_cache_failure_does_not_fail_the_request(test_settings: Settings) -> None:
    class BrokenStore(MemoryStore):
        async def get(self, key: str) -> str | None:
            raise ConnectionError("down")

        async def set(self, key: str, value: str, ttl_seconds: int) -> None:
            raise ConnectionError("down")

    async with running_app(test_settings, lambda _r: reply(), cache_ttl_seconds=60) as (
        client,
        app,
    ):
        app.state.pipeline.cache._store = BrokenStore()
        assert (await client.post(CHAT_URL, json=chat(), headers=AUTH)).status_code == 200


# --- Safety


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("mail bob.smith+x@mail.example.com now", "mail [EMAIL] now"),
        ("card 4111 1111 1111 1111.", "card [CARD]."),
        ("order 4111 1111 1111 1112", "order 4111 1111 1111 1112"),
        ("ssn 123-45-6789", "ssn [SSN]"),
        ("call +91 98765 43210 or (415) 555-0132", "call [PHONE] or [PHONE]"),
        ("key sk-abcdefghijklmnopqrstuvwx", "key [SECRET]"),
        ("v1.2.3 on 2026-12-22 cost 1234567890", "v1.2.3 on 2026-12-22 cost 1234567890"),
    ],
)
def test_redaction_patterns(text: str, expected: str) -> None:
    assert redact(text)[0] == expected


async def test_redacts_before_sending_to_the_provider(test_settings: Settings) -> None:
    sent: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["messages"])
        return reply()

    parts = [{"type": "text", "text": "I am a@b.co"}, {"type": "image_url", "image_url": {}}]
    messages = [{"role": "system", "content": "x@y.org"}, {"role": "user", "content": parts}]
    async with running_app(test_settings, handler, pii_mode="redact") as (client, _):
        await client.post(CHAT_URL, json={"model": "m", "messages": messages}, headers=AUTH)
        assert sent[0][0]["content"] == "[EMAIL]"
        assert sent[0][1]["content"] == [{"type": "text", "text": "I am [EMAIL]"}, parts[1]]
        assert (await last_request(client))["redactions"] == 2


@pytest.mark.parametrize(
    "changes", [{"pii_mode": "block"}, {"blocked_terms": ["Project X", ""]}], ids=["pii", "term"]
)
async def test_blocks_before_reaching_the_provider(
    test_settings: Settings, changes: dict[str, Any]
) -> None:
    async with running_app(test_settings, None, **changes) as (client, _):
        body = chat(text="project x, a@b.co")
        response = await client.post(CHAT_URL, json=body, headers=AUTH)
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "content_blocked"
        assert "a@b.co" not in response.text


# --- Admin


@pytest.mark.parametrize("path", ["usage", "requests", "status", "keys"])
async def test_admin_needs_the_admin_key(test_settings: Settings, path: str) -> None:
    async with running_app(test_settings) as (client, _):
        assert (await client.get(f"/admin/{path}")).status_code == 401
        assert (await client.get(f"/admin/{path}", headers=AUTH)).status_code == 401
        assert (await client.get(f"/admin/{path}", headers=ADMIN)).status_code == 200


async def test_admin_is_closed_without_a_configured_key(test_settings: Settings) -> None:
    async with running_app(test_settings, admin_api_key=SecretStr("")) as (client, _):
        response = await client.get("/admin/keys", headers={"Authorization": "Bearer x"})
        assert response.json()["error"]["code"] == "admin_key_not_configured"


@pytest.mark.parametrize(("days", "buckets"), [(1, 24), (7, 7)])
async def test_usage_summary(test_settings: Settings, days: int, buckets: int) -> None:
    async with running_app(test_settings, lambda _r: reply()) as (client, _):
        for model in ("gpt-4o", "gpt-4o", "gemini/none"):
            await client.post(CHAT_URL, json=chat(model), headers=AUTH)
        usage = (await client.get(f"/admin/usage?days={days}", headers=ADMIN)).json()
        assert (usage["totals"]["requests"], usage["totals"]["errors"]) == (3, 1)
        assert usage["totals"]["cost_usd"] == pytest.approx(0.015)
        assert len(usage["series"]) == buckets
        assert sum(point["requests"] for point in usage["series"]) == 3
        assert [(m["name"], m["requests"]) for m in usage["by_model"]] == [("openai/gpt-4o", 2)]
        assert usage["by_key"][0]["name"] == "env-1"


async def test_dashboard_page_is_served_locked_down(test_settings: Settings) -> None:
    async with running_app(test_settings) as (client, _):
        response = await client.get("/dashboard")
        assert response.status_code == 200
        assert "frame-ancestors 'none'" in response.headers["content-security-policy"]


async def test_routes_are_listed_as_models(test_settings: Settings) -> None:
    async with running_app(
        test_settings, lambda _r: httpx.Response(500), model_routes={"smart": ["ollama/x"]}
    ) as (client, _):
        models = (await client.get("/v1/models", headers=AUTH)).json()["data"]
        assert [model["id"] for model in models] == ["smart"]
