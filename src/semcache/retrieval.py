"""Find passages that can answer a question."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import sparse

from semcache.embedders import Embedder, Vectors
from semcache.keys import Query, normalize

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
Scores = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Passage:
    title: str
    text: str
    section: int
    start: int

    @property
    def end(self) -> int:
        return self.start + len(self.text)


def split(text: str, title: str, section: int, target_words: int = 100) -> list[Passage]:
    """Cut a section at sentence ends into passages of about `target_words`.

    Consecutive passages share one sentence, so that an answer which needs the
    sentence before it is not cut off from it.
    """
    starts = [0, *(m.end() for m in _SENTENCE_END.finditer(text))]
    ends = [*(m.start() for m in _SENTENCE_END.finditer(text)), len(text)]
    passages: list[Passage] = []
    first = 0
    while first < len(starts):
        last, count = first, len(text[starts[first] : ends[first]].split())
        while last + 1 < len(starts) and count < target_words:
            last += 1
            count += len(text[starts[last] : ends[last]].split())
        passages.append(Passage(title, text[starts[first] : ends[last]], section, starts[first]))
        if last + 1 >= len(starts):
            break
        first = max(last, first + 1)
    return passages


class BM25:
    def __init__(self, texts: Sequence[str], k1: float = 1.2, b: float = 0.75) -> None:
        self._column: dict[str, int] = {}
        rows, columns = [], []
        for row, text in enumerate(texts):
            for word in normalize(text).split():
                rows.append(row)
                columns.append(self._column.setdefault(word, len(self._column)))
        shape = (len(texts), len(self._column))
        counts = sparse.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=shape)
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        found_in = np.bincount(counts.indices, minlength=shape[1])
        rarity = np.log(1 + (shape[0] - found_in + 0.5) / (found_in + 0.5))
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        row_of = np.repeat(np.arange(shape[0]), np.diff(counts.indptr))
        weights = counts.data * (k1 + 1) / (counts.data + norm[row_of]) * rarity[counts.indices]
        self._weights = sparse.csr_matrix((weights, counts.indices, counts.indptr), shape).tocsc()

    def score(self, text: str) -> Scores:
        columns = [self._column[w] for w in set(normalize(text).split()) if w in self._column]
        return np.asarray(self._weights[:, columns].sum(axis=1), dtype=np.float64).ravel()


def _best(scores: npt.NDArray[np.floating], count: int) -> npt.NDArray[np.int64]:
    count = min(count, len(scores))
    top = np.argpartition(-scores, count - 1)[:count]
    return np.asarray(top[np.argsort(-scores[top], kind="stable")], dtype=np.int64)


class PassageIndex:
    """BM25 and embedding search over one set of passages."""

    # The usual constant for reciprocal rank fusion. It was not tuned.
    _FUSION = 60

    def __init__(
        self, passages: Sequence[Passage], embedder: Embedder, vectors: Vectors | None = None
    ) -> None:
        self.passages = list(passages)
        texts = [f"{p.title}\n{p.text}" for p in passages]
        self._embedder = embedder
        self._words = BM25(texts)
        self.vectors = embedder.embed(texts) if vectors is None else vectors

    def by_words(self, text: str, count: int) -> list[int]:
        return [int(i) for i in _best(self._words.score(text), count)]

    def by_meaning(self, text: str, count: int) -> list[int]:
        return [int(i) for i in _best(self.vectors @ self._embedder.embed([text])[0], count)]

    def fused(self, text: str, count: int, depth: int = 50) -> list[int]:
        """Reciprocal rank fusion: ranks are comparable, raw scores are not."""
        total: dict[int, float] = {}
        for ranking in (self.by_words(text, depth), self.by_meaning(text, depth)):
            for rank, passage in enumerate(ranking, start=1):
                total[passage] = total.get(passage, 0.0) + 1 / (self._FUSION + rank)
        return sorted(total, key=lambda p: -total[p])[:count]


def search_text(query: Query, turns: int) -> str:
    """The question after the last `turns` questions of the conversation."""
    earlier = [t.question for t in query.history[-turns:]] if turns else []
    return "\n".join([*earlier, query.question])
