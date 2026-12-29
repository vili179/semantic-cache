"""A semantic cache for multi-turn conversations."""

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from semcache.embedders import Embedder, Vectors
from semcache.keys import KeyStrategy, Query, normalize
from semcache.verifier import Verifier, features

CANDIDATES = 10


@dataclass(frozen=True)
class Hit[T]:
    answer: T
    question: str
    score: float


@dataclass(frozen=True)
class _Entry[T]:
    query: Query
    answer: T
    stored_at: float
    conversation: tuple[str, ...]


def _conversation(query: Query, scope: str) -> tuple[str, ...]:
    said = [text for turn in query.history for text in (turn.question, turn.answer)]
    return (scope, *(normalize(text) for text in [*said, query.question]))


class SemanticCache[T]:
    """Return a stored answer when a new query asks for the same thing.

    A conversation that repeats word for word is found by its text, without an
    embedding. The verifier cannot do this: it learned to match a follow-up to
    a standalone question, never a question to itself, and rejects such pairs.

    For all others, search is an exact scan. It has no index to rebuild on eviction and misses
    no neighbor; `evaluation/extras.py` measures where an approximate index
    starts to pay off.

    `scope` separates answers that must never be shared, such as those of two
    tenants, two models or two system prompts.
    """

    def __init__(
        self,
        embedder: Embedder,
        key: KeyStrategy,
        threshold: float,
        verifier: Verifier | None = None,
        capacity: int = 10_000,
        ttl_seconds: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        exact: bool = True,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._embedder = embedder
        self._key = key
        self._threshold = threshold
        self._verifier = verifier
        self._capacity = capacity
        self._ttl = ttl_seconds
        self._clock = clock
        self._match_exact = exact
        # Slot numbers in order of last use, oldest first.
        self._entries: OrderedDict[int, _Entry[T]] = OrderedDict()
        self._exact: dict[tuple[str, ...], int] = {}
        self._free: list[int] = []
        self._keys: Vectors = np.empty((0, 0), dtype=np.float32)
        self._questions: Vectors = np.empty((0, 0), dtype=np.float32)
        self._scopes = np.empty(0, dtype=np.int64)
        self._scope_ids: dict[str, int] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._entries)

    def _encode(self, query: Query) -> tuple[Vectors, Vectors]:
        key = self._key.encode([query], self._embedder)[0]
        return key, self._embedder.embed([query.question])[0]

    def get(self, query: Query, scope: str = "") -> Hit[T] | None:
        if scope not in self._scope_ids:
            return None
        conversation = _conversation(query, scope)
        with self._lock:
            self._drop_expired()
            if self._match_exact and conversation in self._exact:
                return self._use(self._exact[conversation], 1.0)
        # Embedding can be a network call, so it happens outside the lock.
        key, question = self._encode(query)
        with self._lock:
            return self._search(query, key, question, scope)

    def _search(self, query: Query, key: Vectors, question: Vectors, scope: str) -> Hit[T] | None:
        self._drop_expired()
        slots = np.flatnonzero(self._scopes == self._scope_ids[scope])
        if not len(slots):
            return None
        similarity = self._keys[slots] @ key
        if len(slots) > CANDIDATES:
            nearest = np.argpartition(-similarity, CANDIDATES)[:CANDIDATES]
            slots, similarity = slots[nearest], similarity[nearest]
        scores = similarity
        if self._verifier is not None:
            candidates = [self._entries[int(s)].query for s in slots]
            scores = self._verifier.score(
                features(
                    query,
                    candidates,
                    self._questions[slots] @ question,
                    similarity,
                    self._verifier.weights,
                )
            )
        best = int(scores.argmax())
        if scores[best] < self._threshold:
            return None
        return self._use(int(slots[best]), float(scores[best]))

    def _use(self, slot: int, score: float) -> Hit[T]:
        self._entries.move_to_end(slot)
        entry = self._entries[slot]
        return Hit(entry.answer, entry.query.question, score)

    def put(self, query: Query, answer: T, scope: str = "") -> None:
        key, question = self._encode(query)
        conversation = _conversation(query, scope)
        with self._lock:
            self._drop_expired()
            if conversation in self._exact:
                # Two users asked at the same time, and both missed.
                self._remove(self._exact[conversation])
            if len(self._entries) >= self._capacity:
                self._remove(next(iter(self._entries)))
            slot = self._free.pop() if self._free else self._grow(len(key))
            self._keys[slot] = key
            self._questions[slot] = question
            self._scopes[slot] = self._scope_ids.setdefault(scope, len(self._scope_ids))
            self._entries[slot] = _Entry(query, answer, self._clock(), conversation)
            self._exact[conversation] = slot

    def _grow(self, dimensions: int) -> int:
        """Double the arrays, so that adding n entries copies O(n) rows."""
        used = len(self._scopes)
        size = min(max(64, 2 * used), self._capacity)
        for name in ("_keys", "_questions"):
            grown = np.zeros((size, dimensions), dtype=np.float32)
            if used:
                grown[:used] = getattr(self, name)
            setattr(self, name, grown)
        self._scopes = np.concatenate([self._scopes, np.full(size - used, -1, dtype=np.int64)])
        self._free = list(range(size - 1, used, -1))
        return used

    def _remove(self, slot: int) -> None:
        del self._exact[self._entries.pop(slot).conversation]
        self._scopes[slot] = -1
        self._free.append(slot)

    def _drop_expired(self) -> None:
        if self._ttl is None:
            return
        oldest = self._clock() - self._ttl
        for slot in [s for s, e in self._entries.items() if e.stored_at < oldest]:
            self._remove(slot)
