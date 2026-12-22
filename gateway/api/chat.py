import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from gateway.core.errors import GatewayError
from gateway.core.pipeline import ChatPipeline
from gateway.core.security import Caller, require_api_key
from gateway.providers.base import Provider
from gateway.providers.registry import ProviderRegistry

router = APIRouter(prefix="/v1", tags=["openai"])


class ChatCompletionRequest(BaseModel):
    """The fields the gateway reads. Everything else is passed to the provider unchanged."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    messages: list[dict[str, Any]] = Field(min_length=1)
    stream: bool | None = None


@router.post("/chat/completions", response_model=None)
async def chat_completions(
    payload: ChatCompletionRequest,
    request: Request,
    caller: Annotated[Caller, Depends(require_api_key)],
    cache_control: Annotated[str, Header()] = "",
) -> Response:
    """Create a chat completion with the model or route named in ``model``.

    Send ``Cache-Control: no-cache`` for a fresh reply, or ``no-store`` to skip the cache.
    """
    pipeline: ChatPipeline = request.app.state.pipeline
    return await pipeline.handle(caller, payload.model_dump(exclude_unset=True), cache_control)


@router.get("/models", dependencies=[Depends(require_api_key)])
async def list_models(request: Request) -> dict[str, Any]:
    """List routes, and models from every reachable provider, as ``model`` expects them."""
    registry: ProviderRegistry = request.app.state.providers
    pipeline: ChatPipeline = request.app.state.pipeline
    routes = [
        {"id": name, "object": "model", "owned_by": "gateway"}
        for name in pipeline.router.route_names
    ]
    results = await asyncio.gather(*(_provider_models(p) for p in registry.providers))
    available = [models for models in results if models is not None]
    if not available and not routes:
        raise GatewayError(
            502,
            "No configured provider could list its models.",
            error_type="provider_error",
            code="provider_unavailable",
        )
    return {"object": "list", "data": routes + [m for models in available for m in models]}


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
