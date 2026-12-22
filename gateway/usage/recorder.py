import logging
import time
from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway.core.security import Caller
from gateway.db.models import RequestLog
from gateway.limits.limiter import Limiter
from gateway.usage.pricing import PriceBook
from gateway.usage.tokens import Usage

logger = logging.getLogger(__name__)


@dataclass
class RequestRecord:
    """Collects what happened to one request until it is saved."""

    caller: Caller
    requested_model: str
    stream: bool
    model: str | None = None
    status: int = 200
    error: str | None = None
    cache: str | None = None
    attempts: int = 0
    redactions: int = 0
    usage: Usage = field(default_factory=Usage)
    embedding_cost: float = 0.0
    started: float = field(default_factory=time.perf_counter)


class UsageRecorder:
    def __init__(
        self, sessions: async_sessionmaker[AsyncSession], prices: PriceBook, limiter: Limiter
    ) -> None:
        self._sessions = sessions
        self._prices = prices
        self._limiter = limiter

    async def save(self, record: RequestRecord) -> None:
        """Store the record. A failure is logged, not raised: the caller has their reply."""
        cost: float | None = 0.0
        if record.model and record.usage.total:
            cost = self._prices.cost(record.model, record.usage)
        if cost is not None:
            cost += record.embedding_cost
        row = RequestLog(
            created_at=int(time.time()),
            caller_id=record.caller.id,
            caller_name=record.caller.name,
            requested_model=record.requested_model[:200],
            model=record.model[:200] if record.model else None,
            stream=record.stream,
            status=record.status,
            error=record.error[:100] if record.error else None,
            cache=record.cache,
            attempts=record.attempts,
            redactions=record.redactions,
            prompt_tokens=record.usage.prompt_tokens,
            completion_tokens=record.usage.completion_tokens,
            tokens_estimated=record.usage.estimated,
            cost_usd=cost,
            latency_ms=round((time.perf_counter() - record.started) * 1000),
        )
        try:
            async with self._sessions() as session:
                session.add(row)
                await session.commit()
        except Exception:
            logger.exception("Could not save usage for a request")
        await self._limiter.add_tokens(record.caller, record.usage.total)
