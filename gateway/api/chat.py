import asyncio
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.types import Receive, Scope, Send

from gateway.core.errors import GatewayError
from gateway.core.security import require_api_key
from gateway.providers.base import Provider, ProviderStream
from gateway.providers.registry import ProviderRegistry

router = APIRouter(prefix="/v1", tags=["openai"], dependencies=[Depends(require_api_key)])


class ChatCompletionRequest(BaseModel):
    """The fields the gateway reads. Everything else is passed to the provider unchanged."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    messages: list[dict[str, Any]] = Field(min_length=1)
    stream: bool | None = None


class ProviderStreamingResponse(StreamingResponse):
    """Closes the provider connection however the response ends, including on disconnect."""

    def __init__(self, stream: ProviderStream) -> None:
        super().__init__(
            stream,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
        self._stream = stream

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._stream.aclose()


@router.post("/chat/completions", response_model=None)
async def chat_completions(payload: ChatCompletionRequest, request: Request) -> Response:
    """Create a chat completion with the provider named in ``model``."""
    registry: ProviderRegistry = request.app.state.providers
    provider, model = registry.resolve(payload.model)
    body = {**payload.model_dump(exclude_unset=True), "model": model}

    if payload.stream:
        return ProviderStreamingResponse(await provider.open_chat_stream(body))
    return JSONResponse(await provider.chat(body))


@router.get("/models")
async def list_models(request: Request) -> dict[str, Any]:
    """List models from every reachable provider, named the way ``model`` expects them."""
    registry: ProviderRegistry = request.app.state.providers
    results = await asyncio.gather(*(_provider_models(p) for p in registry.providers))
    available = [models for models in results if models is not None]
    if not available:
        raise GatewayError(
            502,
            "No configured provider could list its models.",
            error_type="provider_error",
            code="provider_unavailable",
        )
    return {"object": "list", "data": [model for models in available for model in models]}


async def _provider_models(provider: Provider) -> list[dict[str, Any]] | None:
    """Return the provider's models, or None if it failed, so one outage hides only itself."""
    try:
        models = await provider.list_models()
    except GatewayError:
        return None
    # Gemini lists its models as "models/<name>".
    return [
        {**model, "id": f"{provider.name}/{model['id'].removeprefix('models/')}"}
        for model in models
    ]
