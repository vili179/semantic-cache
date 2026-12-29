"""Score cache lookups, choose thresholds and estimate uncertainty."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from evaluation.data import Task
from semcache.embedders import Vectors


@dataclass(frozen=True)
class Outcomes:
    """The nearest entry of every lookup, before any threshold."""

    similarity: npt.NDArray[np.float64]
    correct: npt.NDArray[np.bool_]
    repeat: npt.NDArray[np.bool_]
    conversation: npt.NDArray[np.str_]
    nearest: npt.NDArray[np.int64]


@dataclass(frozen=True)
class Rates:
    correct_hits: float
    false_hits: float
    wrong_entries: float

    def precision(self, repeat_share: float) -> float:
        good = repeat_share * self.correct_hits
        bad = repeat_share * self.wrong_entries + (1 - repeat_share) * self.false_hits
        return good / (good + bad) if good + bad else float("nan")

    def calls_avoided(self, repeat_share: float) -> float:
        hits = self.correct_hits + self.wrong_entries
        return repeat_share * hits + (1 - repeat_share) * self.false_hits


def outcomes(task: Task, entries: Vectors, lookups: Vectors) -> Outcomes:
    similarity = lookups @ entries.T
    nearest = similarity.argmax(axis=1)
    ids = np.array([e.turn for e in task.entries])
    repeat = np.array([q.repeat for q in task.lookups])
    return Outcomes(
        similarity=similarity.max(axis=1).astype(np.float64),
        correct=repeat & (ids[nearest] == np.array([q.turn for q in task.lookups])),
        repeat=repeat,
        conversation=np.array([q.conversation for q in task.lookups]),
        nearest=nearest.astype(np.int64),
    )


def rates(result: Outcomes, threshold: float) -> Rates:
    hit = result.similarity >= threshold
    repeats = max(int(result.repeat.sum()), 1)
    new = max(int((~result.repeat).sum()), 1)
    return Rates(
        correct_hits=float((hit & result.correct).sum() / repeats),
        false_hits=float((hit & ~result.repeat).sum() / new),
        wrong_entries=float((hit & result.repeat & ~result.correct).sum() / repeats),
    )


def choose_threshold(result: Outcomes, budget: float) -> float:
    """Lowest threshold that keeps both error rates within the budget.

    Lowering a threshold never removes a hit, so the lowest one that fits also
    has the highest correct hit rate.
    """
    best = float(np.nextafter(result.similarity.max(), np.inf))
    for threshold in np.unique(result.similarity)[::-1]:
        scored = rates(result, float(threshold))
        if scored.false_hits > budget or scored.wrong_entries > budget:
            break
        best = float(threshold)
    return best


def threshold_for_false_hits(result: Outcomes, limit: float) -> float:
    """Lowest threshold whose false hit rate stays within the limit."""
    scores = np.sort(result.similarity[~result.repeat])[::-1]
    allowed = int(np.floor(limit * len(scores) + 1e-9))
    if allowed >= len(scores):
        return float(result.similarity.min())
    return float(np.nextafter(scores[allowed], np.inf))


def bootstrap(
    result: Outcomes, threshold: float, samples: int = 2000, seed: int = 0
) -> npt.NDArray[np.float64]:
    """Resampled (correct, false, wrong) rates, one row per sample.

    The same seed gives the same conversations for every method, so rows from
    two methods can be subtracted to get a paired difference.
    """
    names, group = np.unique(result.conversation, return_inverse=True)
    hit = result.similarity >= threshold
    flags = np.stack(
        [
            hit & result.correct,
            hit & ~result.repeat,
            hit & result.repeat & ~result.correct,
            result.repeat,
            ~result.repeat,
        ],
        axis=1,
    ).astype(np.float64)
    totals = np.zeros((len(names), flags.shape[1]))
    np.add.at(totals, group, flags)
    draws = np.random.default_rng(seed).integers(0, len(names), (samples, len(names)))
    summed = totals[draws].sum(axis=1)
    return np.stack(
        [summed[:, 0] / summed[:, 3], summed[:, 1] / summed[:, 4], summed[:, 2] / summed[:, 3]],
        axis=1,
    )


def curve(result: Outcomes, points: int = 60) -> list[list[float]]:
    """(false hit rate, correct hit rate) pairs as the threshold falls."""
    steps = np.quantile(result.similarity, np.linspace(1, 0, points))
    scored = [rates(result, float(t)) for t in steps]
    return [[round(r.false_hits, 4), round(r.correct_hits, 4)] for r in scored]
