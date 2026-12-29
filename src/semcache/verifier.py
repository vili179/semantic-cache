"""Decide whether a retrieved entry answers the same question.

Similarity ranks entries well but separates them badly: "When did Charlie
Parker die?" and "How old was Charlie Parker at death?" score higher than most
true repeats. The verifier adds evidence that a single vector loses, such as
which rare words of one question the other conversation never mentions.
"""

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from sklearn.ensemble import HistGradientBoostingClassifier

from semcache.keys import Query, normalize

Features = npt.NDArray[np.float64]

FEATURE_NAMES = (
    "question similarity",
    "key similarity",
    "lead over next entry",
    "words explained, lower",
    "words explained, higher",
    "words shared, lower",
    "words shared, higher",
    "same question word",
    "conflicting numbers",
)

SIMILARITY_FEATURES = FEATURE_NAMES[:3]
WORD_FEATURES = FEATURE_NAMES[3:]

_QUESTION_WORDS = ("who", "whom", "whose", "what", "when", "where", "which", "why", "how")
_NUMBER = re.compile(r"\d+")


@dataclass(frozen=True)
class WordWeights:
    """Inverse document frequency, so that names count more than "did"."""

    documents: int = 0
    counts: dict[str, int] = field(default_factory=dict)

    @classmethod
    def fit(cls, texts: Iterable[str]) -> "WordWeights":
        counts: Counter[str] = Counter()
        documents = 0
        for text in texts:
            documents += 1
            counts.update(words(text))
        return cls(documents, dict(counts))

    def __call__(self, word: str) -> float:
        return math.log((self.documents + 1) / (self.counts.get(word, 0) + 1))

    def share(self, asked: frozenset[str], known: frozenset[str]) -> float:
        """Weighted share of `asked` that also appears in `known`."""
        total = sum(self(w) for w in asked)
        return sum(self(w) for w in asked & known) / total if total else 1.0


def words(text: str) -> frozenset[str]:
    return frozenset(normalize(text).split())


def _question_word(text: str) -> str:
    return next((w for w in normalize(text).split() if w in _QUESTION_WORDS), "")


@dataclass(frozen=True)
class _Parsed:
    question: frozenset[str]
    everything: frozenset[str]
    question_word: str
    numbers: frozenset[str]

    @classmethod
    def of(cls, query: Query) -> "_Parsed":
        said = [query.question]
        for turn in query.history:
            said += [turn.question, turn.answer]
        return cls(
            question=words(query.question),
            everything=words(" ".join(said)),
            question_word=_question_word(query.question),
            numbers=frozenset(_NUMBER.findall(query.question)),
        )


def _text_features(query: Query, entries: Sequence[Query], weights: WordWeights) -> Features:
    """Word evidence for one query against its retrieved entries.

    Lower and higher replace "query side" and "entry side", so that the score
    does not depend on which of the two was asked first.
    """
    asked = _Parsed.of(query)
    rows = []
    for entry in entries:
        kept = _Parsed.of(entry)
        explained = (
            weights.share(asked.question, kept.everything),
            weights.share(kept.question, asked.everything),
        )
        shared = (
            weights.share(asked.question, kept.question),
            weights.share(kept.question, asked.question),
        )
        rows.append(
            [
                min(explained),
                max(explained),
                min(shared),
                max(shared),
                float(asked.question_word == kept.question_word),
                float(bool(asked.numbers and kept.numbers and asked.numbers != kept.numbers)),
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def features(
    query: Query,
    entries: Sequence[Query],
    question_similarity: npt.NDArray[np.floating],
    key_similarity: npt.NDArray[np.floating],
    weights: WordWeights,
) -> Features:
    """One row per retrieved entry, in the order of `FEATURE_NAMES`."""
    ranked = np.sort(key_similarity)[::-1]
    runner_up = ranked[1] if len(ranked) > 1 else 0.0
    rival = np.where(key_similarity == ranked[0], runner_up, ranked[0])
    return np.column_stack(
        [
            question_similarity,
            key_similarity,
            key_similarity - rival,
            _text_features(query, entries, weights),
        ]
    )


class Verifier:
    """Estimate the chance that an entry answers the query."""

    def __init__(self, weights: WordWeights) -> None:
        self.weights = weights
        # Shallow trees and a low rate: about one candidate in twenty is a match,
        # so there are few positive examples to learn from.
        self._model = HistGradientBoostingClassifier(
            max_leaf_nodes=15, learning_rate=0.05, max_iter=200, random_state=0
        )

    def fit(self, rows: Features, is_match: npt.NDArray[np.bool_]) -> "Verifier":
        self._model.fit(rows, is_match)
        return self

    def score(self, rows: Features) -> npt.NDArray[np.float64]:
        return np.asarray(self._model.predict_proba(rows)[:, 1], dtype=np.float64)
