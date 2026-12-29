"""HTTP service: uvicorn --factory semcache.service:from_environment"""

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StringConstraints

from semcache.cache import SemanticCache
from semcache.chat import Assistant
from semcache.embedders import MiniLM, StoredEmbedder
from semcache.keys import WeightedAverage
from semcache.rag import Answer, GeminiWriter, Rag
from semcache.retrieval import Passage, PassageIndex


class Message(BaseModel):
    session_id: Annotated[str, StringConstraints(min_length=1, max_length=100)]
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class Source(BaseModel):
    title: str
    text: str


class ChatReply(BaseModel):
    answer: str
    from_cache: bool
    sources: list[Source]


class Stats(BaseModel):
    hits: int
    misses: int
    entries: int


def _sources(passages: Sequence[Passage]) -> list[Source]:
    return [Source(title=p.title, text=p.text) for p in passages]


def create_app(assistant: Assistant) -> FastAPI:
    app = FastAPI(title="Semantic cache for multi-turn RAG")

    # Plain functions, not coroutines: FastAPI runs them in worker threads, so
    # a slow model call does not stop the event loop.
    @app.post("/chat")
    def chat(message: Message) -> ChatReply:
        try:
            reply = assistant.ask(message.session_id, message.message)
        except Exception as error:
            # The provider's message can hold request details, so it is not
            # passed on. The cause stays in the server log.
            raise HTTPException(502, "The answer service failed. Try again.") from error
        return ChatReply(
            answer=reply.text, from_cache=reply.from_cache, sources=_sources(reply.sources)
        )

    @app.get("/stats")
    def stats() -> Stats:
        return Stats(hits=assistant.hits, misses=assistant.misses, entries=assistant.entries)

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


def from_environment() -> FastAPI:
    """Load what `python -m evaluation.build_service` wrote."""
    folder = Path(os.environ.get("SEMCACHE_ARTIFACTS", "artifacts"))
    embedder = StoredEmbedder(MiniLM(folder / "minilm"))
    passages = [Passage(**p) for p in json.loads((folder / "passages.json").read_text())]
    index = PassageIndex(passages, embedder, np.load(folder / "passages.npy"))
    settings = joblib.load(folder / "verifier.joblib")
    cache: SemanticCache[Answer] = SemanticCache(
        embedder,
        WeightedAverage(settings["turns"], settings["history_weight"]),
        settings["threshold"],
        settings["verifier"],
        ttl_seconds=float(os.environ.get("SEMCACHE_TTL_SECONDS", 86_400)),
    )
    return create_app(Assistant(Rag(index, GeminiWriter()), cache))
