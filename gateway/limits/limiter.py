import logging
import time
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway.core.errors import GatewayError
from gateway.core.security import Caller
from gateway.core.store import Store
from gateway.db.models import RequestLog
from gateway.usage.pricing import PriceBook

logger = logging.getLogger(__name__)

WINDOW_SECONDS = 60


class Limiter:
    """Per-key limits: requests and tokens per clock minute, and spend per calendar month (UTC).

    Tokens and spend are known only after a reply, so requests already running can go a
    little over. If the counter store is down, the per-minute limits are skipped; the
    budget is read from the database and refuses requests when it cannot be checked.
    """

    def __init__(
        self, store: Store, sessions: async_sessionmaker[AsyncSession], prices: PriceBook
    ) -> None:
        self._store = store
        self._sessions = sessions
        self._prices = prices

    async def check_rate(self, caller: Caller) -> None:
        if caller.requests_per_minute:
            used = await self._add("requests", caller, 1)
            if used > caller.requests_per_minute:
                raise _rate_error(f"{caller.requests_per_minute} requests per minute")
        if caller.tokens_per_minute:
            used = await self._add("tokens", caller, 0)
            if used >= caller.tokens_per_minute:
                raise _rate_error(f"{caller.tokens_per_minute} tokens per minute")

    async def add_tokens(self, caller: Caller, tokens: int) -> None:
        if caller.tokens_per_minute and tokens:
            await self._add("tokens", caller, tokens)

    async def check_budget(self, caller: Caller, models: list[str]) -> None:
        if caller.monthly_budget_usd is None:
            return
        for model in models:
            if self._prices.find(model) is None:
                raise GatewayError(
                    400,
                    f"'{model}' has no known price, so this key's budget cannot cover it. "
                    "Add it to MODEL_PRICES.",
                    error_type="invalid_request_error",
                    code="model_price_unknown",
                    param="model",
                )
        now = datetime.now(UTC)
        month_start = int(datetime(now.year, now.month, 1, tzinfo=UTC).timestamp())
        try:
            async with self._sessions() as session:
                spent = await session.scalar(
                    select(func.sum(RequestLog.cost_usd)).where(
                        RequestLog.caller_id == caller.id, RequestLog.created_at >= month_start
                    )
                )
        except (SQLAlchemyError, OSError) as exc:
            logger.error("Budget check failed: %s", type(exc).__name__)
            raise GatewayError(
                503,
                "The gateway cannot check this key's budget right now.",
                error_type="server_error",
                code="database_unavailable",
            ) from exc
        if (spent or 0.0) >= caller.monthly_budget_usd:
            raise GatewayError(
                429,
                f"This key has used its monthly budget of ${caller.monthly_budget_usd:g}.",
                error_type="insufficient_quota",
                code="budget_exceeded",
            )

    async def _add(self, kind: str, caller: Caller, amount: int) -> int:
        window = int(time.time()) // WINDOW_SECONDS
        try:
            return await self._store.add(
                f"limit:{kind}:{caller.id}:{window}", amount, 2 * WINDOW_SECONDS
            )
        except Exception as exc:
            logger.warning("Rate limit store failed: %s", type(exc).__name__)
            return 0


def _rate_error(limit: str) -> GatewayError:
    retry_after = WINDOW_SECONDS - int(time.time()) % WINDOW_SECONDS
    return GatewayError(
        429,
        f"This key is limited to {limit}. Try again in {retry_after} seconds.",
        error_type="rate_limit_error",
        code="rate_limit_exceeded",
        headers={"Retry-After": str(retry_after)},
    )
