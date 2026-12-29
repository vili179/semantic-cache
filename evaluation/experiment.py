"""Run lookups through the same scoring that the cache uses."""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from sklearn.model_selection import GroupKFold

from evaluation.data import Task
from evaluation.metrics import Outcomes, outcomes
from semcache.cache import CANDIDATES
from semcache.embedders import Embedder
from semcache.keys import KeyStrategy, QuestionOnly
from semcache.verifier import FEATURE_NAMES, Features, Verifier, WordWeights, features


def by_similarity(task: Task, key: KeyStrategy, embedder: Embedder) -> Outcomes:
    return outcomes(
        task,
        key.encode([e.query for e in task.entries], embedder),
        key.encode([q.query for q in task.lookups], embedder),
    )


def candidate_rows(
    task: Task, key: KeyStrategy, embedder: Embedder, weights: WordWeights
) -> tuple[Features, npt.NDArray[np.bool_], npt.NDArray[np.int64]]:
    """Features, match labels and entry numbers of each lookup's candidates."""
    entries = [e.query for e in task.entries]
    lookups = [q.query for q in task.lookups]
    key_similarity = key.encode(lookups, embedder) @ key.encode(entries, embedder).T
    plain = QuestionOnly()
    question_similarity = plain.encode(lookups, embedder) @ plain.encode(entries, embedder).T
    nearest = np.argpartition(-key_similarity, CANDIDATES, axis=1)[:, :CANDIDATES]
    rows, matches = [], []
    for i, lookup in enumerate(task.lookups):
        found = nearest[i]
        rows.append(
            features(
                lookup.query,
                [entries[j] for j in found],
                question_similarity[i, found],
                key_similarity[i, found],
                weights,
            )
        )
        matches.append([lookup.repeat and task.entries[j].turn == lookup.turn for j in found])
    return np.stack(rows), np.asarray(matches, dtype=np.bool_), nearest.astype(np.int64)


def fit_verifier(
    task: Task, key: KeyStrategy, embedder: Embedder, weights: WordWeights
) -> Verifier:
    rows, matches, _ = candidate_rows(task, key, embedder, weights)
    return Verifier(weights).fit(rows.reshape(-1, rows.shape[-1]), matches.ravel())


def out_of_fold(
    task: Task,
    key: KeyStrategy,
    embedder: Embedder,
    weights: WordWeights,
    names: Sequence[str] = FEATURE_NAMES,
    folds: int = 5,
) -> Outcomes:
    """Score every lookup with a verifier that never saw its conversation."""
    rows, matches, nearest = candidate_rows(task, key, embedder, weights)
    rows = rows[..., [FEATURE_NAMES.index(n) for n in names]]
    groups = np.array([q.conversation for q in task.lookups])
    scores = np.zeros(matches.shape)
    for train, held_out in GroupKFold(folds).split(rows, groups=groups):
        verifier = Verifier(weights).fit(
            rows[train].reshape(-1, rows.shape[-1]), matches[train].ravel()
        )
        flat = rows[held_out].reshape(-1, rows.shape[-1])
        scores[held_out] = verifier.score(flat).reshape(matches[held_out].shape)
    return pick_best(task, scores, matches, nearest)


def by_verifier(task: Task, key: KeyStrategy, embedder: Embedder, verifier: Verifier) -> Outcomes:
    rows, matches, nearest = candidate_rows(task, key, embedder, verifier.weights)
    scores = verifier.score(rows.reshape(-1, rows.shape[-1])).reshape(matches.shape)
    return pick_best(task, scores, matches, nearest)


def pick_best(
    task: Task,
    scores: npt.NDArray[np.float64],
    matches: npt.NDArray[np.bool_],
    nearest: npt.NDArray[np.int64],
) -> Outcomes:
    best = scores.argmax(axis=1)
    row = np.arange(len(best))
    return Outcomes(
        similarity=scores[row, best],
        correct=matches[row, best],
        repeat=np.array([q.repeat for q in task.lookups]),
        conversation=np.array([q.conversation for q in task.lookups]),
        nearest=nearest[row, best],
    )
