from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from gateway.usage.pricing import ModelPrice


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "llm-gateway"
    environment: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)

    # A local file by default. Docker Compose uses Postgres and Redis instead.
    database_url: str = "sqlite+aiosqlite:///./gateway.db"
    redis_url: str = ""  # Blank keeps counters and the exact cache in memory.
    readiness_check_timeout_seconds: float = Field(default=2.0, gt=0.0, le=30.0)

    db_pool_size: int = Field(default=5, ge=1)
    db_max_overflow: int = Field(default=10, ge=0)

    # Keys that callers must send to use the gateway, separated by commas.
    gateway_api_keys: SecretStr = SecretStr("")

    # Unlocks /admin and the dashboard.
    admin_api_key: SecretStr = SecretStr("")

    # Providers. All but Ollama are enabled by setting their API key.
    default_provider: Literal["openai", "anthropic", "gemini", "ollama"] = "openai"
    provider_timeout_seconds: float = Field(default=120.0, gt=0.0)
    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str = "https://api.openai.com/v1"
    gemini_api_key: SecretStr = SecretStr("")
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    ollama_base_url: str = "http://localhost:11434"
    anthropic_api_key: SecretStr = SecretStr("")
    anthropic_base_url: str = "https://api.anthropic.com/v1"

    # Limits. Zero means no limit.
    default_requests_per_minute: int = Field(default=60, ge=0)
    model_prices: dict[str, ModelPrice] = {}

    # Routing. Each route is a name and the models to try for it, in order.
    model_routes: dict[str, list[str]] = {}
    max_retries: int = Field(default=2, ge=0, le=10)
    breaker_threshold: int = Field(default=5, ge=1)
    breaker_cooldown_seconds: float = Field(default=30.0, gt=0.0)

    # Caching. Zero turns it off; semantic caching also needs an embedding model.
    cache_ttl_seconds: int = Field(default=0, ge=0)
    semantic_cache_embedding_model: str = ""
    semantic_cache_similarity: float = Field(default=0.95, gt=0.0, le=1.0)

    # Safety, applied to message text on its way in.
    pii_mode: Literal["off", "redact", "block"] = "off"
    blocked_terms: list[str] = []

    @field_validator("model_routes")
    @classmethod
    def _routes_have_models(cls, routes: dict[str, list[str]]) -> dict[str, list[str]]:
        for name, models in routes.items():
            if not name or not models or not all(models):
                raise ValueError(f"route '{name}' needs a name and at least one model")
        return routes

    @property
    def gateway_api_key_list(self) -> list[str]:
        keys = self.gateway_api_keys.get_secret_value().split(",")
        return [key.strip() for key in keys if key.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance for the process."""
    return Settings()
