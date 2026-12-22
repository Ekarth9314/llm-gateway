from collections.abc import AsyncIterator
from typing import Any, Protocol


class ProviderStream(Protocol):
    """An open streaming response. The caller must always call ``aclose``."""

    def __aiter__(self) -> AsyncIterator[bytes]:
        """Yield server-sent events in the OpenAI chat completion chunk format."""
        ...

    async def aclose(self) -> None: ...


class Provider(Protocol):
    """What the gateway needs from an LLM provider.

    Requests and responses use the OpenAI format; an adapter for a provider with its own
    format translates both ways. Failures are raised as ``GatewayError``.
    """

    @property
    def name(self) -> str: ...

    async def chat(self, body: dict[str, Any]) -> dict[str, Any]: ...

    async def open_chat_stream(self, body: dict[str, Any]) -> ProviderStream: ...

    async def embed(self, model: str, text: str) -> tuple[list[float], int]:
        """Return the embedding of ``text`` and the number of tokens used."""
        ...

    async def list_models(self) -> list[dict[str, Any]]: ...
