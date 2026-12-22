import time
from typing import Protocol

from redis.asyncio import Redis

MAX_MEMORY_VALUES = 2000


class Store(Protocol):
    """Short-lived counters and values shared by rate limiting and caching."""

    async def add(self, key: str, amount: int, ttl_seconds: int) -> int: ...

    async def get(self, key: str) -> str | None: ...

    async def set(self, key: str, value: str, ttl_seconds: int) -> None: ...


class RedisStore:
    """Shared by every gateway process that uses the same Redis."""

    def __init__(self, client: Redis) -> None:
        self._client = client

    async def add(self, key: str, amount: int, ttl_seconds: int) -> int:
        async with self._client.pipeline(transaction=True) as pipe:
            pipe.incrby(key, amount)
            pipe.expire(key, ttl_seconds)
            results = await pipe.execute()
        return int(results[0])

    async def get(self, key: str) -> str | None:
        value = await self._client.get(key)
        return None if value is None else str(value)

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        await self._client.set(key, value, ex=ttl_seconds)


class MemoryStore:
    """Used when no Redis is configured. Private to one process and lost on restart."""

    def __init__(self) -> None:
        self._counters: dict[str, tuple[int, float]] = {}
        self._values: dict[str, tuple[str, float]] = {}

    async def add(self, key: str, amount: int, ttl_seconds: int) -> int:
        now = time.monotonic()
        if key not in self._counters:
            self._counters = {k: v for k, v in self._counters.items() if v[1] > now}
        total = self._counters.get(key, (0, 0.0))[0] + amount
        self._counters[key] = (total, now + ttl_seconds)
        return total

    async def get(self, key: str) -> str | None:
        value, expires = self._values.get(key, (None, 0.0))
        return value if expires > time.monotonic() else None

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        self._values.pop(key, None)
        while len(self._values) >= MAX_MEMORY_VALUES:
            del self._values[next(iter(self._values))]
        self._values[key] = (value, time.monotonic() + ttl_seconds)
