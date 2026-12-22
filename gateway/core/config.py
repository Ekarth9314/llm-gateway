from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "llm-gateway"
    environment: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)

    database_url: str = "postgresql+asyncpg://gateway:gateway@localhost:5432/llm_gateway"
    redis_url: str = "redis://localhost:6379/0"
    readiness_check_timeout_seconds: float = Field(default=2.0, gt=0.0, le=30.0)

    db_pool_size: int = Field(default=5, ge=1)
    db_max_overflow: int = Field(default=10, ge=0)

    # Keys that callers must send to use the gateway, separated by commas.
    gateway_api_keys: SecretStr = SecretStr("")

    # Providers. OpenAI and Gemini are enabled by setting their API key.
    default_provider: Literal["openai", "gemini", "ollama"] = "openai"
    provider_timeout_seconds: float = Field(default=120.0, gt=0.0)
    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str = "https://api.openai.com/v1"
    gemini_api_key: SecretStr = SecretStr("")
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    ollama_base_url: str = "http://localhost:11434"
    anthropic_api_key: SecretStr = SecretStr("")  # No adapter yet.

    @property
    def gateway_api_key_list(self) -> list[str]:
        keys = self.gateway_api_keys.get_secret_value().split(",")
        return [key.strip() for key in keys if key.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance for the process."""
    return Settings()
