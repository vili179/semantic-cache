"""Put the cache in front of an answering system, one history per session."""

import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from semcache.cache import SemanticCache
from semcache.keys import Query, Turn
from semcache.rag import Answer
from semcache.retrieval import Passage

NOT_FOUND = "I could not find this in the sources."


class Answerer(Protocol):
    def answer(self, history: Sequence[Turn], question: str) -> Answer: ...


@dataclass(frozen=True)
class Reply:
    text: str
    from_cache: bool
    sources: tuple[Passage, ...] = ()


@dataclass
class _Session:
    turns: list[Turn] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


class Assistant:
    """Safe to call from several threads.

    Turns of one session run one after another, because each needs the history
    of the last. Different sessions only share the short cache operations, so a
    slow model call never blocks another user.
    """

    def __init__(
        self,
        answerer: Answerer,
        cache: SemanticCache[Answer],
        scope: str = "",
        max_sessions: int = 10_000,
        max_turns: int = 20,
    ) -> None:
        self._answerer = answerer
        self._cache = cache
        self._scope = scope
        self._max_sessions = max_sessions
        self._max_turns = max_turns
        self._sessions: OrderedDict[str, _Session] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @property
    def entries(self) -> int:
        return len(self._cache)

    def _session(self, session_id: str) -> _Session:
        with self._lock:
            session = self._sessions.setdefault(session_id, _Session())
            self._sessions.move_to_end(session_id)
            if len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
            return session

    def ask(self, session_id: str, question: str) -> Reply:
        session = self._session(session_id)
        with session.lock:
            query = Query(question, tuple(session.turns))
            hit = self._cache.get(query, self._scope)
            if hit is not None:
                answer = hit.answer
            else:
                answer = self._answerer.answer(query.history, question)
                # The next user may ask after the missing source was added.
                if answer.text != NOT_FOUND:
                    self._cache.put(query, answer, self._scope)
            # Cached answers join the history too, or the next follow-up would
            # refer to something that the model never saw.
            session.turns.append(Turn(question, answer.text))
            del session.turns[: -self._max_turns]
            with self._lock:
                self.hits += hit is not None
                self.misses += hit is None
            return Reply(answer.text, hit is not None, answer.sources)
