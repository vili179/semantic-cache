"""Baselines that compare words and use no embedding.

Each scores every entry in the cache, so none of them depends on retrieval by
embedding.
"""

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt
from scipy import sparse

from evaluation.data import Task
from evaluation.metrics import Outcomes
from semcache.keys import Query, normalize
from semcache.verifier import WordWeights

Scores = npt.NDArray[np.float64]


def _question(query: Query) -> str:
    return query.question


def _questions(query: Query) -> str:
    return " ".join([*(t.question for t in query.history), query.question])


def _everything(query: Query) -> str:
    return " ".join([*(f"{t.question} {t.answer}" for t in query.history), query.question])


class _Counts:
    """Word counts of a task's texts over one shared vocabulary."""

    def __init__(self, task: Task, weights: WordWeights) -> None:
        self.entries = [e.query for e in task.entries]
        self.lookups = [q.query for q in task.lookups]
        said = {
            w for q in [*self.entries, *self.lookups] for w in normalize(_everything(q)).split()
        }
        self.column = {w: i for i, w in enumerate(sorted(said))}
        self.weight = np.array([weights(w) for w in self.column])

    def of(self, queries: Sequence[Query], text: Callable[[Query], str]) -> sparse.csr_matrix:
        rows, columns = [], []
        for row, query in enumerate(queries):
            for word in normalize(text(query)).split():
                rows.append(row)
                columns.append(self.column[word])
        shape = (len(queries), len(self.column))
        return sparse.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=shape)


def _shares(asked: sparse.csr_matrix, known: sparse.csr_matrix, weight: Scores) -> Scores:
    """Weighted share of each asked row's words that each known row contains."""
    asked, known = asked.sign(), known.sign()
    total = np.maximum(asked @ weight, 1e-9)
    covered = np.asarray((asked.multiply(weight) @ known.T).toarray(), dtype=np.float64)
    return np.asarray(covered / total[:, None], dtype=np.float64)


def bm25(task: Task, weights: WordWeights, k1: float = 1.2, b: float = 0.75) -> Scores:
    """BM25 of all questions so far, divided by the best score a query can get.

    Without the division, long queries score higher and one threshold cannot
    serve all of them.
    """
    counts = _Counts(task, weights)
    documents = counts.of(counts.entries, _questions)
    lengths = np.asarray(documents.sum(axis=1)).ravel()
    norm = k1 * (1 - b + b * lengths / lengths.mean())
    rows = np.repeat(np.arange(documents.shape[0]), np.diff(documents.indptr))
    documents.data = documents.data * (k1 + 1) / (documents.data + norm[rows])
    asked = counts.of(counts.lookups, _questions).sign().multiply(counts.weight).tocsr()
    best = np.maximum(np.asarray(asked.sum(axis=1)).ravel() * (k1 + 1), 1e-9)
    scores = np.asarray((asked @ documents.T).toarray(), dtype=np.float64)
    return np.asarray(scores / best[:, None], dtype=np.float64)


def rare_words(task: Task, weights: WordWeights, evidence: float = 40.0) -> Scores:
    """How well each question's rare words are covered by the other side.

    The lower of the two coverages counts, because one unexplained name is
    enough to make two questions different. Coverage alone gives a perfect
    score to "where was he born?" in two unrelated conversations, so it is
    scaled by the weight of the matched words: names count, small talk does not.
    `evidence` is the matched weight that earns half of the full score.
    """
    counts = _Counts(task, weights)
    asked, kept = counts.of(counts.lookups, _question), counts.of(counts.entries, _question)
    asked_share = _shares(asked, counts.of(counts.entries, _everything), counts.weight)
    kept_share = _shares(kept, counts.of(counts.lookups, _everything), counts.weight).T
    matched = np.maximum(
        asked_share * (asked.sign() @ counts.weight)[:, None],
        kept_share * (kept.sign() @ counts.weight)[None, :],
    )
    return np.asarray(np.minimum(asked_share, kept_share) * matched / (matched + evidence))


WORD_BASELINES: dict[str, Callable[[Task, WordWeights], Scores]] = {
    "BM25": bm25,
    "rare-word overlap": rare_words,
}


def by_words(
    task: Task, score: Callable[[Task, WordWeights], Scores], weights: WordWeights
) -> Outcomes:
    scores = score(task, weights)
    nearest = scores.argmax(axis=1)
    ids = np.array([e.turn for e in task.entries])
    repeat = np.array([q.repeat for q in task.lookups])
    return Outcomes(
        similarity=scores.max(axis=1),
        correct=repeat & (ids[nearest] == np.array([q.turn for q in task.lookups])),
        repeat=repeat,
        conversation=np.array([q.conversation for q in task.lookups]),
        nearest=nearest.astype(np.int64),
    )
