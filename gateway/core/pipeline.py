import json
import logging
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

from gateway.cache.service import CachedReply, CacheLookup, ResponseCache
from gateway.core.errors import GatewayError
from gateway.core.security import Caller
from gateway.limits.limiter import Limiter
from gateway.providers.base import ProviderStream
from gateway.routing.router import ModelRouter, Target
from gateway.safety.scanner import SafetyScanner
from gateway.usage.recorder import RequestRecord, UsageRecorder
from gateway.usage.tokens import estimate_usage, read_usage

logger = logging.getLogger(__name__)

STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
_EVENT_END = re.compile(rb"\r?\n\r?\n")


@dataclass
class ChatPipeline:
    """Takes a chat request through limits, safety, cache, routing, and usage recording."""

    limiter: Limiter
    scanner: SafetyScanner
    router: ModelRouter
    cache: ResponseCache
    recorder: UsageRecorder

    async def handle(self, caller: Caller, body: dict[str, Any], cache_control: str) -> Response:
        record = RequestRecord(caller, body["model"], stream=bool(body.get("stream")))
        try:
            return await self._handle(body, cache_control.lower(), record)
        except Exception as exc:
            if isinstance(exc, GatewayError):
                record.status, record.error = exc.status_code, exc.code or exc.error_type
                record.attempts = exc.attempts
            else:
                record.status, record.error = 500, "internal_error"
            await self.recorder.save(record)
            raise

    async def _handle(
        self, body: dict[str, Any], cache_control: str, record: RequestRecord
    ) -> Response:
        caller = record.caller
        await self.limiter.check_rate(caller)
        messages, record.redactions = self.scanner.apply(body["messages"])
        body = {**body, "messages": messages}
        targets = self.router.targets(body["model"])
        await self.limiter.check_budget(caller, [target.name for target in targets])

        lookup: CacheLookup | None = None
        if self.cache.enabled and "no-store" not in cache_control:
            read = "no-cache" not in cache_control
            lookup = await self.cache.lookup(caller, targets, body, read=read)
            record.embedding_cost = lookup.embedding_cost
            if lookup.reply is not None:
                record.model, record.cache = lookup.reply.model, lookup.kind
                await self.recorder.save(record)
                return _replay(lookup.reply, lookup.kind or "")

        if record.stream:
            return await self._stream(body, targets, record, lookup)

        async def call(target: Target) -> dict[str, Any]:
            return await target.provider.chat({**body, "model": target.model})

        outcome = await self.router.run(targets, call)
        reply = outcome.result
        record.model, record.attempts = outcome.target.name, outcome.attempts
        record.usage = read_usage(reply.get("usage")) or estimate_usage(
            messages, len(json.dumps(reply.get("choices")))
        )
        await self.recorder.save(record)
        if lookup is not None:
            await self.cache.store(lookup, CachedReply(record.model, reply))
        return JSONResponse(reply, headers=_headers(record.model, "miss"))

    async def _stream(
        self,
        body: dict[str, Any],
        targets: list[Target],
        record: RequestRecord,
        lookup: CacheLookup | None,
    ) -> Response:
        options = body.get("stream_options")
        options = options if isinstance(options, dict) else {}
        # Always ask for usage, so streamed requests are counted and billed like the rest.
        upstream = {**body, "stream_options": {**options, "include_usage": True}}

        async def call(target: Target) -> ProviderStream:
            return await target.provider.open_chat_stream({**upstream, "model": target.model})

        # Fallback is only possible until the first byte is sent to the caller.
        outcome = await self.router.run(targets, call)
        record.model, record.attempts = outcome.target.name, outcome.attempts
        stream = MeteredStream(
            outcome.result,
            record,
            body["messages"],
            show_usage=bool(options.get("include_usage")),
            recorder=self.recorder,
            cache=self.cache,
            lookup=lookup,
        )
        return MeteredResponse(stream, headers=_headers(record.model, "miss"))


class MeteredStream:
    """Relays events to the caller while reading usage, then records and caches the reply."""

    def __init__(
        self,
        stream: ProviderStream,
        record: RequestRecord,
        messages: list[dict[str, Any]],
        *,
        show_usage: bool,
        recorder: UsageRecorder,
        cache: ResponseCache,
        lookup: CacheLookup | None,
    ) -> None:
        self._stream = stream
        self._record = record
        self._messages = messages
        self._show_usage = show_usage
        self._recorder = recorder
        self._cache = cache
        self._lookup = lookup
        self._sent: list[bytes] = []
        self._characters = 0
        self._has_usage = False
        self._complete = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        buffer = b""
        async for chunk in self._stream:
            buffer += chunk
            *events, buffer = _EVENT_END.split(buffer)
            for event in events:
                if self._read(event):
                    yield self._keep(event)
        if buffer.strip() and self._read(buffer):
            yield self._keep(buffer)

    def _keep(self, event: bytes) -> bytes:
        event += b"\n\n"
        if self._lookup is not None:
            self._sent.append(event)
        return event

    def _read(self, event: bytes) -> bool:
        """Take what the record needs from an event. Return whether to pass the event on."""
        data = b"\n".join(
            line[5:].strip() for line in event.splitlines() if line.startswith(b"data:")
        )
        if data == b"[DONE]":
            self._complete = True
            return True
        try:
            payload = json.loads(data)
        except ValueError:
            return bool(event.strip())
        if not isinstance(payload, dict):
            return True

        if error := payload.get("error"):
            code = error.get("code") if isinstance(error, dict) else None
            self._record.error = str(code or "stream_error")
        choices = payload.get("choices") or []
        for choice in choices:
            delta = choice.get("delta") if isinstance(choice, dict) else None
            if delta:
                self._characters += _text_length(delta)
        if usage := read_usage(payload.get("usage")):
            self._record.usage, self._has_usage = usage, True
            # The caller didn't ask for this extra event, and some clients trip over it.
            return bool(choices) or self._show_usage
        return True

    async def finish(self) -> None:
        await self._stream.aclose()
        if not self._has_usage:
            self._record.usage = estimate_usage(self._messages, self._characters)
        if not self._complete and self._record.error is None:
            self._record.error = "stream_incomplete"
        await self._recorder.save(self._record)
        if self._lookup is not None and self._complete and self._record.error is None:
            text = b"".join(self._sent).decode("utf-8", errors="replace")
            await self._cache.store(self._lookup, CachedReply(self._record.model or "", text))


class MeteredResponse(StreamingResponse):
    """Finishes the stream however the response ends, including when the caller disconnects."""

    def __init__(self, stream: MeteredStream, headers: dict[str, str]) -> None:
        super().__init__(
            stream, media_type="text/event-stream", headers={**STREAM_HEADERS, **headers}
        )
        self._stream = stream

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._stream.finish()


def _headers(model: str, cache: str) -> dict[str, str]:
    # Header values must be Latin-1, and a model name comes from the caller.
    safe_model = re.sub(r"[^\x21-\x7e]", "?", model)
    return {"X-Gateway-Model": safe_model, "X-Gateway-Cache": cache}


def _replay(reply: CachedReply, kind: str) -> Response:
    headers = _headers(reply.model, kind)
    if isinstance(reply.payload, str):
        return Response(
            reply.payload, media_type="text/event-stream", headers={**STREAM_HEADERS, **headers}
        )
    return JSONResponse(reply.payload, headers=headers)


def _text_length(value: object) -> int:
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return sum(_text_length(item) for item in value.values())
    if isinstance(value, list):
        return sum(_text_length(item) for item in value)
    return 0
