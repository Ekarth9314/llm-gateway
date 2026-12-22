import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Literal

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway.core.security import Caller
from gateway.core.store import Store
from gateway.db.models import SemanticCacheEntry
from gateway.routing.router import Target
from gateway.usage.pricing import PriceBook
from gateway.usage.tokens import Usage

logger = logging.getLogger(__name__)

# Without pgvector, similarity is computed in Python over the newest entries only.
MAX_SCANNED_ENTRIES = 200


@dataclass(frozen=True)
class CachedReply:
    """A stored reply: a JSON object, or the event stream text of a streamed one."""

    model: str
    payload: dict[str, Any] | str


@dataclass
class CacheLookup:
    """The result of a lookup, holding what is needed to store the reply after a miss."""

    key: str
    reply: CachedReply | None = None
    kind: Literal["exact", "semantic"] | None = None
    scope: str | None = None
    embedding: list[float] | None = None
    embedding_cost: float = 0.0


class ResponseCache:
    """Reuses replies to identical requests and, optionally, to very similar ones.

    Entries belong to one caller, so one key never sees another key's replies. Any cache
    failure counts as a miss.
    """

    def __init__(
        self,
        store: Store,
        sessions: async_sessionmaker[AsyncSession],
        prices: PriceBook,
        *,
        ttl_seconds: int,
        embedder: Target | None,
        similarity: float,
    ) -> None:
        self._store = store
        self._sessions = sessions
        self._prices = prices
        self._ttl = ttl_seconds
        self._embedder = embedder
        self._similarity = similarity

    @property
    def enabled(self) -> bool:
        return self._ttl > 0

    async def lookup(
        self, caller: Caller, targets: list[Target], body: dict[str, Any], *, read: bool
    ) -> CacheLookup:
        """Find a stored reply. With ``read`` false, only prepare to store a fresh one."""
        identity = [caller.id, [target.name for target in targets]]
        request = {name: value for name, value in body.items() if name != "model"}
        lookup = CacheLookup(key=f"cache:{_digest([*identity, request])}")
        try:
            if read and (stored := await self._store.get(lookup.key)):
                lookup.reply, lookup.kind = _load(stored), "exact"
                return lookup
        except Exception as exc:
            logger.warning("Cache read failed: %s", type(exc).__name__)

        question = _last_question(request["messages"])
        if self._embedder is None or question is None:
            return lookup
        # Everything but the wording of the last question has to match exactly.
        context = {**request, "messages": [*request["messages"][:-1], "<question>"]}
        scope = _digest([*identity, context, self._embedder.name])
        try:
            embedding, tokens = await self._embedder.provider.embed(self._embedder.model, question)
            usage = Usage(prompt_tokens=tokens)
            lookup.embedding_cost = self._prices.cost(self._embedder.name, usage) or 0.0
            lookup.scope, lookup.embedding = scope, embedding
            if read and (stored := await self._find_similar(scope, embedding)):
                lookup.reply, lookup.kind = _load(stored), "semantic"
        except Exception as exc:
            logger.warning("Semantic cache lookup failed: %s", type(exc).__name__)
        return lookup

    async def store(self, lookup: CacheLookup, reply: CachedReply) -> None:
        entry = json.dumps({"model": reply.model, "payload": reply.payload})
        try:
            await self._store.set(lookup.key, entry, self._ttl)
            if lookup.scope is None or lookup.embedding is None:
                return
            now = int(time.time())
            async with self._sessions() as session:
                await session.execute(
                    delete(SemanticCacheEntry).where(SemanticCacheEntry.expires_at <= now)
                )
                session.add(
                    SemanticCacheEntry(
                        scope=lookup.scope,
                        embedding=lookup.embedding,
                        entry=entry,
                        expires_at=now + self._ttl,
                    )
                )
                await session.commit()
        except Exception as exc:
            logger.warning("Cache write failed: %s", type(exc).__name__)

    async def _find_similar(self, scope: str, embedding: list[float]) -> str | None:
        current = (
            SemanticCacheEntry.scope == scope,
            SemanticCacheEntry.expires_at > int(time.time()),
        )
        async with self._sessions() as session:
            if session.get_bind().dialect.name == "postgresql":
                distance = SemanticCacheEntry.embedding.cosine_distance(embedding)
                row = (
                    await session.execute(
                        select(SemanticCacheEntry.entry, distance)
                        .where(*current)
                        .order_by(distance)
                        .limit(1)
                    )
                ).first()
                return row[0] if row and 1 - row[1] >= self._similarity else None

            rows = await session.execute(
                select(SemanticCacheEntry.entry, SemanticCacheEntry.embedding)
                .where(*current)
                .order_by(SemanticCacheEntry.id.desc())
                .limit(MAX_SCANNED_ENTRIES)
            )
            best_score, best_entry = 0.0, None
            for entry, vector in rows:
                score = _cosine(embedding, vector)
                if score > best_score:
                    best_score, best_entry = score, entry
            return best_entry if best_score >= self._similarity else None


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _load(stored: str) -> CachedReply:
    data = json.loads(stored)
    return CachedReply(model=data["model"], payload=data["payload"])


def _last_question(messages: list[dict[str, Any]]) -> str | None:
    last = messages[-1]
    # Any other field on the message would be left out of the scope, so skip those requests.
    if set(last) != {"role", "content"} or last["role"] != "user":
        return None
    content = last["content"]
    return content if isinstance(content, str) and content.strip() else None


def _cosine(a: list[float], b: list[float]) -> float:
    size = math.hypot(*a) * math.hypot(*b)
    return math.sumprod(a, b) / size if size else 0.0
