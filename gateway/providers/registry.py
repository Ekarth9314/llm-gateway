import httpx

from gateway.core.config import Settings
from gateway.core.errors import GatewayError
from gateway.providers.base import Provider
from gateway.providers.openai_compatible import OpenAICompatibleProvider

PROVIDER_NAMES = ("openai", "anthropic", "gemini", "ollama")


class ProviderRegistry:
    """Holds the configured providers and picks one from a requested model name."""

    def __init__(self, providers: list[Provider], default: str) -> None:
        self._providers = {provider.name: provider for provider in providers}
        self._default = default

    @property
    def providers(self) -> list[Provider]:
        return list(self._providers.values())

    def resolve(self, model: str) -> tuple[Provider, str]:
        """Split ``provider/model``; a name with no known provider prefix uses the default."""
        prefix, separator, rest = model.partition("/")
        if separator and prefix in PROVIDER_NAMES:
            name, model = prefix, rest
        else:
            name = self._default

        if not model:
            raise GatewayError(
                400,
                "The model name is empty after the provider prefix.",
                error_type="invalid_request_error",
                param="model",
            )
        provider = self._providers.get(name)
        if provider is None:
            raise GatewayError(
                400,
                f"Provider '{name}' is not configured. Set {name.upper()}_API_KEY on the gateway.",
                error_type="invalid_request_error",
                code="provider_not_configured",
                param="model",
            )
        return provider, model


def build_registry(settings: Settings, client: httpx.AsyncClient) -> ProviderRegistry:
    """Create an adapter for each provider that has the settings it needs."""
    providers: list[Provider] = []
    if openai_key := settings.openai_api_key.get_secret_value():
        providers.append(
            OpenAICompatibleProvider(
                "openai", base_url=settings.openai_base_url, api_key=openai_key, client=client
            )
        )
    if anthropic_key := settings.anthropic_api_key.get_secret_value():
        # Anthropic's own OpenAI-compatible endpoint. It ignores some options, such as
        # reasoning_effort, and has no prompt caching; a native adapter would lift that.
        providers.append(
            OpenAICompatibleProvider(
                "anthropic",
                base_url=settings.anthropic_base_url,
                api_key=anthropic_key,
                client=client,
            )
        )
    if gemini_key := settings.gemini_api_key.get_secret_value():
        providers.append(
            OpenAICompatibleProvider(
                "gemini", base_url=settings.gemini_base_url, api_key=gemini_key, client=client
            )
        )
    # Ollama runs locally and needs no key.
    providers.append(
        OpenAICompatibleProvider(
            "ollama", base_url=f"{settings.ollama_base_url.rstrip('/')}/v1", client=client
        )
    )
    return ProviderRegistry(providers, settings.default_provider)
