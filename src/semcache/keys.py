"""Turn a conversation into the vector that a cache lookup compares."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from semcache.embedders import Embedder, Vectors, unit


@dataclass(frozen=True)
class Turn:
    question: str
    answer: str = ""


@dataclass(frozen=True)
class Query:
    question: str
    history: tuple[Turn, ...] = ()


class KeyStrategy(Protocol):
    @property
    def name(self) -> str: ...

    def encode(self, queries: Sequence[Query], embedder: Embedder) -> Vectors: ...


@dataclass(frozen=True)
class QuestionOnly:
    name: str = "question only"

    def encode(self, queries: Sequence[Query], embedder: Embedder) -> Vectors:
        return embedder.embed([q.question for q in queries])


@dataclass(frozen=True)
class JoinedTurns:
    """Embed recent turns and the question as one text.

    A long history can drown out the question. `turns` limits how much.
    """

    turns: int
    answers: bool = False

    @property
    def name(self) -> str:
        return f"joined, {self.turns} turns{' with answers' if self.answers else ''}"

    def text(self, query: Query) -> str:
        parts: list[str] = []
        for turn in query.history[-self.turns :]:
            parts.append(turn.question)
            if self.answers and turn.answer:
                parts.append(turn.answer)
        return "\n".join([*parts, query.question])

    def encode(self, queries: Sequence[Query], embedder: Embedder) -> Vectors:
        return embedder.embed([self.text(q) for q in queries])


@dataclass(frozen=True)
class WeightedAverage:
    """Average the question vector with the vectors of earlier questions.

    Earlier questions were embedded when they were asked, so a lookup costs one
    new embedding however long the conversation is.
    """

    turns: int
    history_weight: float

    @property
    def name(self) -> str:
        return f"weighted, {self.turns} turns, history {self.history_weight:g}"

    def encode(self, queries: Sequence[Query], embedder: Embedder) -> Vectors:
        texts = [[t.question for t in q.history[-self.turns :]] + [q.question] for q in queries]
        vectors = embedder.embed([text for group in texts for text in group])
        keys = np.empty((len(queries), vectors.shape[1]), dtype=np.float32)
        start = 0
        for row, group in enumerate(texts):
            question = start + len(group) - 1
            keys[row] = vectors[question]
            if question > start:
                history = vectors[start:question].mean(axis=0)
                keys[row] = (1 - self.history_weight) * vectors[
                    question
                ] + self.history_weight * history / np.linalg.norm(history)
            start = question + 1
        return unit(keys)


def normalize(text: str) -> str:
    """Key for the exact-match baseline: ignore case, spacing and punctuation."""
    kept = "".join(c if c.isalnum() else " " for c in text.lower())
    return " ".join(kept.split())
