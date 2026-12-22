import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from gateway.core.errors import GatewayError, Recovery
from gateway.providers.base import Provider
from gateway.providers.registry import ProviderRegistry

logger = logging.getLogger(__name__)

BASE_DELAY_SECONDS = 0.5
MAX_DELAY_SECONDS = 5.0


@dataclass(frozen=True)
class Target:
    provider: Provider
    model: str

    @property
    def name(self) -> str:
        return f"{self.provider.name}/{self.model}"


@dataclass(frozen=True)
class Outcome[T]:
    result: T
    target: Target
    attempts: int


class CircuitBreaker:
    """Stops calling a provider that keeps failing, then lets one request test it."""

    def __init__(self, threshold: int, cooldown_seconds: float) -> None:
        self._threshold = threshold
        self._cooldown = cooldown_seconds
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        return self._opened_at is not None

    def allow(self) -> bool:
        if self._opened_at is None:
            return True
        now = time.monotonic()
        if now - self._opened_at < self._cooldown:
            return False
        # Restart the cooldown so that only this one request goes through as the test.
        self._opened_at = now
        return True

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self._threshold:
            self._opened_at = time.monotonic()

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None


class ModelRouter:
    def __init__(
        self,
        registry: ProviderRegistry,
        *,
        routes: dict[str, list[str]],
        max_retries: int,
        breaker_threshold: int,
        breaker_cooldown_seconds: float,
    ) -> None:
        self._registry = registry
        self._routes = routes
        self._max_retries = max_retries
        self.breakers = {
            provider.name: CircuitBreaker(breaker_threshold, breaker_cooldown_seconds)
            for provider in registry.providers
        }

    @property
    def route_names(self) -> list[str]:
        return list(self._routes)

    def targets(self, model: str) -> list[Target]:
        """Return the models to try, in order. Unconfigured providers in a route are skipped."""
        if model not in self._routes:
            return [Target(*self._registry.resolve(model))]
        targets: list[Target] = []
        error: GatewayError | None = None
        for entry in self._routes[model]:
            try:
                targets.append(Target(*self._registry.resolve(entry)))
            except GatewayError as exc:
                error = exc
        if not targets:
            assert error is not None  # Settings reject empty routes.
            raise error
        return targets

    async def run[T](
        self, targets: list[Target], call: Callable[[Target], Awaitable[T]]
    ) -> Outcome[T]:
        """Call each target in turn, with retries, until one succeeds."""
        attempts = 0
        error: GatewayError | None = None
        for target in targets:
            breaker = self.breakers[target.provider.name]
            for retry in range(self._max_retries + 1):
                if not breaker.allow():
                    error = error or GatewayError(
                        503,
                        f"Provider '{target.provider.name}' keeps failing and is paused briefly.",
                        error_type="provider_error",
                        code="provider_paused",
                    )
                    break
                attempts += 1
                try:
                    result = await call(target)
                except GatewayError as exc:
                    error = exc
                    error.attempts = attempts
                    if exc.provider_down:
                        breaker.record_failure()
                    elif exc.recovery is Recovery.NONE:
                        breaker.record_success()
                        raise
                    delay = _retry_delay(exc, retry)
                    if retry == self._max_retries or delay is None:
                        break
                    await asyncio.sleep(delay)
                else:
                    breaker.record_success()
                    return Outcome(result, target, attempts)
            logger.warning("Giving up on %s", target.name)
        assert error is not None  # There is always at least one target.
        error.attempts = attempts
        raise error


def _retry_delay(error: GatewayError, retry: int) -> float | None:
    """Return how long to wait before retrying, or None to move on to the next model."""
    if error.recovery is not Recovery.RETRY:
        return None
    retry_after = (error.headers or {}).get("Retry-After")
    if retry_after is not None:
        try:
            seconds = float(retry_after)
        except ValueError:
            return None
        return seconds if 0 <= seconds <= MAX_DELAY_SECONDS else None
    ceiling = min(BASE_DELAY_SECONDS * 2.0**retry, MAX_DELAY_SECONDS)
    return random.uniform(ceiling / 2, ceiling)
