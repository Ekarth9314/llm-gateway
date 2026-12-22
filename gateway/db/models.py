from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, BigInteger, Float, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# SQLite only auto-increments plain INTEGER primary keys.
BigId = BigInteger().with_variant(Integer, "sqlite")


class Base(DeclarativeBase):
    """All times are whole seconds since the Unix epoch, so every database groups them alike."""


class ApiKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[int] = mapped_column(BigId, primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    key_hash: Mapped[str] = mapped_column(String(64), unique=True)
    hint: Mapped[str] = mapped_column(String(16))
    requests_per_minute: Mapped[int | None]
    tokens_per_minute: Mapped[int | None]
    monthly_budget_usd: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[int] = mapped_column(BigInteger)
    revoked_at: Mapped[int | None] = mapped_column(BigInteger)


class RequestLog(Base):
    """One gateway request. Prompt and reply text are never stored here."""

    __tablename__ = "request_logs"
    __table_args__ = (Index("ix_request_logs_caller_time", "caller_id", "created_at"),)

    id: Mapped[int] = mapped_column(BigId, primary_key=True)
    created_at: Mapped[int] = mapped_column(BigInteger, index=True)
    caller_id: Mapped[str] = mapped_column(String(64))
    caller_name: Mapped[str] = mapped_column(String(100))
    requested_model: Mapped[str] = mapped_column(String(200))
    model: Mapped[str | None] = mapped_column(String(200))
    stream: Mapped[bool]
    status: Mapped[int]
    error: Mapped[str | None] = mapped_column(String(100))
    cache: Mapped[str | None] = mapped_column(String(10))
    attempts: Mapped[int]
    redactions: Mapped[int]
    prompt_tokens: Mapped[int]
    completion_tokens: Mapped[int]
    tokens_estimated: Mapped[bool]
    # NULL means the model has no known price.
    cost_usd: Mapped[float | None] = mapped_column(Float)
    latency_ms: Mapped[int]


class SemanticCacheEntry(Base):
    __tablename__ = "semantic_cache"

    id: Mapped[int] = mapped_column(BigId, primary_key=True)
    scope: Mapped[str] = mapped_column(String(64), index=True)
    embedding: Mapped[list[float]] = mapped_column(Vector().with_variant(JSON(), "sqlite"))
    entry: Mapped[str] = mapped_column(Text)
    expires_at: Mapped[int] = mapped_column(BigInteger, index=True)
