"""Put the cache in front of a language model, one history per session."""

import os
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from semcache.cache import SemanticCache
from semcache.keys import Query, Turn


class Model(Protocol):
    def answer(self, history: Sequence[Turn], question: str) -> str: ...


@dataclass(frozen=True)
class Reply:
    text: str
    from_cache: bool


class Assistant:
    def __init__(self, model: Model, cache: SemanticCache, scope: str = "") -> None:
        self._model = model
        self._cache = cache
        self._scope = scope
        self._sessions: defaultdict[str, list[Turn]] = defaultdict(list)

    def ask(self, session_id: str, question: str) -> Reply:
        history = self._sessions[session_id]
        query = Query(question, tuple(history))
        hit = self._cache.get(query, self._scope)
        if hit is not None:
            reply = Reply(hit.answer, from_cache=True)
        else:
            reply = Reply(self._model.answer(history, question), from_cache=False)
            self._cache.put(query, reply.text, self._scope)
        # Cached answers join the history too, or the next follow-up would refer
        # to something that the model never saw.
        history.append(Turn(question, reply.text))
        return reply


class GeminiChat:
    _URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        api_key: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self._model = model
        self._key = api_key or os.environ["GEMINI_API_KEY"]
        self._client = client or httpx.Client(timeout=60)

    def answer(self, history: Sequence[Turn], question: str) -> str:
        contents: list[dict[str, Any]] = []
        for turn in history:
            contents.append({"role": "user", "parts": [{"text": turn.question}]})
            contents.append({"role": "model", "parts": [{"text": turn.answer}]})
        contents.append({"role": "user", "parts": [{"text": question}]})
        response = self._client.post(
            f"{self._URL}/{self._model}:generateContent",
            headers={"x-goog-api-key": self._key},
            json={"contents": contents},
        )
        response.raise_for_status()
        parts = response.json()["candidates"][0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts)
        if not text:
            # An empty answer would be cached and returned to everyone who asks.
            raise ValueError("the model returned no text")
        return text
