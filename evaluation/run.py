"""Choose settings on development data, freeze them, then score held-out data.

    python -m evaluation.run develop --model minilm
    python -m evaluation.run test --model minilm
    python -m evaluation.run develop --development-size 242 --test-size 242

`develop` writes `results/<model>-frozen.json`. `test` only reads it. A run on
fewer conversations has its size in the file name.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.data import (
    LabeledTurn,
    Task,
    build_task,
    load_cast,
    load_qrecc,
    usable,
    without_pages,
)
from evaluation.experiment import by_similarity, by_verifier, fit_verifier, out_of_fold
from evaluation.metrics import (
    Outcomes,
    bootstrap,
    choose_threshold,
    curve,
    rates,
    threshold_for_false_hits,
)
from evaluation.words import WORD_BASELINES, by_words
from semcache.embedders import Embedder, Gemini, MiniLM, StoredEmbedder, Truncated
from semcache.keys import JoinedTurns, KeyStrategy, QuestionOnly, WeightedAverage
from semcache.verifier import (
    FEATURE_NAMES,
    SIMILARITY_FEATURES,
    WORD_FEATURES,
    Verifier,
    WordWeights,
)

BUDGET = 0.02
FULL_SIZE = 3000
DEVELOPMENT_SEED, TEST_SEED = 11, 12
RESULTS = Path("results")
VERIFIED_KEY = WeightedAverage(20, 0.35)
VERIFIED = "verified"
ABLATIONS = {
    "verified, similarities only": SIMILARITY_FEATURES,
    "verified, words only": WORD_FEATURES,
}
CONTEXT_KEYS: tuple[KeyStrategy, ...] = (
    JoinedTurns(1),
    JoinedTurns(3),
    JoinedTurns(20),
    JoinedTurns(1, answers=True),
    WeightedAverage(3, 0.35),
    WeightedAverage(3, 0.5),
    WeightedAverage(20, 0.35),
    WeightedAverage(20, 0.5),
)
# Joined text needs its own embedding for every turn, which a free quota cannot
# cover. The averages reuse the vectors of single questions.
FRUGAL_KEYS = tuple(k for k in CONTEXT_KEYS if isinstance(k, WeightedAverage))
DIMENSIONS = (3072, 1536, 768, 256, 128)


def development_turns(data: Path) -> list[LabeledTurn]:
    held_out = {t.page for t in load_qrecc(data / "qrecc_test.json") if t.page}
    return without_pages(usable(load_qrecc(data / "qrecc_train.json")), held_out)


def interval(samples: Any) -> list[float]:
    return [round(float(v), 4) for v in np.percentile(samples, [2.5, 97.5])]


def describe(result: Outcomes, threshold: float) -> dict[str, Any]:
    drawn = bootstrap(result, threshold)
    scored = rates(result, threshold)
    return {
        "threshold": round(threshold, 6),
        "nearest_is_right": round(float(result.correct[result.repeat].mean()), 4),
        **{k: round(v, 4) for k, v in asdict(scored).items()},
        **{f"{k}_95": interval(drawn[:, i]) for i, k in enumerate(asdict(scored))},
    }


def size(task: Task) -> dict[str, int]:
    return {
        "conversations": len(task.lookups) // 2,
        "entries": len(task.entries),
        "repeat_lookups": sum(q.repeat for q in task.lookups),
        "new_lookups": sum(not q.repeat for q in task.lookups),
    }


def by_name(name: str) -> KeyStrategy:
    return next(k for k in (QuestionOnly(), *CONTEXT_KEYS) if k.name == name)


def develop(
    task: Task, embedder: Embedder, weights: WordWeights, keys: Sequence[KeyStrategy]
) -> dict[str, Any]:
    scored = {}
    for key in (QuestionOnly(), *keys):
        result = by_similarity(task, key, embedder)
        scored[key.name] = describe(result, choose_threshold(result, BUDGET))
    for name, score in WORD_BASELINES.items():
        result = by_words(task, score, weights)
        scored[name] = describe(result, choose_threshold(result, BUDGET))
    for name, used in ((VERIFIED, FEATURE_NAMES), *ABLATIONS.items()):
        result = out_of_fold(task, VERIFIED_KEY, embedder, weights, used)
        scored[name] = describe(result, choose_threshold(result, BUDGET))
    best = max((k.name for k in keys), key=lambda n: scored[n]["correct_hits"])
    return {"embedder": embedder.name, "best_context_key": best, "methods": scored}


def held_out(
    task: Task, embedder: Embedder, verifier: Verifier, frozen: dict[str, Any]
) -> dict[str, Any]:
    """Score the baselines, the best context key and the verifier.

    `at_equal_false_hits` gives every baseline the threshold that spends the
    verifier's false hits on this same data. That favors the baselines, since
    their threshold is then picked on the data they are scored on.
    """
    results = {
        name: by_similarity(task, by_name(name), embedder)
        for name in (QuestionOnly().name, frozen["best_context_key"])
    }
    results |= {n: by_words(task, s, verifier.weights) for n, s in WORD_BASELINES.items()}
    results[VERIFIED] = by_verifier(task, VERIFIED_KEY, embedder, verifier)
    thresholds = {n: frozen["methods"][n]["threshold"] for n in results}
    draws = {n: bootstrap(r, thresholds[n])[:, 0] for n, r in results.items()}
    spent = rates(results[VERIFIED], thresholds[VERIFIED]).false_hits
    equal = {n: threshold_for_false_hits(r, spent) for n, r in results.items() if n != VERIFIED}
    verified = bootstrap(results[VERIFIED], thresholds[VERIFIED])[:, 0]
    return {
        "size": size(task),
        "at_equal_false_hits": {
            n: {
                **describe(results[n], t),
                "verified_minus": interval(verified - bootstrap(results[n], t)[:, 0]),
            }
            for n, t in equal.items()
        },
        "methods": {n: describe(r, thresholds[n]) for n, r in results.items()},
        "curves": {n: curve(r) for n, r in results.items()},
        "verified_minus": {
            n: interval(draws[VERIFIED] - d) for n, d in draws.items() if n != VERIFIED
        },
    }


def make_embedder(args: argparse.Namespace) -> StoredEmbedder:
    inner: Embedder
    if args.model == "minilm":
        inner = MiniLM(args.minilm)
        return StoredEmbedder(inner, args.store, batch_size=4096)
    return StoredEmbedder(Gemini(args.model), args.store)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["count", "develop", "test"])
    parser.add_argument("--model", default="minilm")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--minilm", type=Path, default=Path("data/minilm"))
    parser.add_argument("--store", type=Path, default=Path("data/embeddings.sqlite"))
    parser.add_argument("--development-size", type=int, default=FULL_SIZE)
    parser.add_argument("--test-size", type=int, default=2000)
    args = parser.parse_args()

    turns = development_turns(args.data)
    weights = WordWeights.fit(t.rewrite for t in turns)
    development = build_task(turns, args.development_size, DEVELOPMENT_SEED)
    tests = {
        "qrecc_test": build_task(
            usable(load_qrecc(args.data / "qrecc_test.json")), args.test_size, TEST_SEED
        ),
        "cast": build_task(usable(load_cast(args.data / "cast")), None, TEST_SEED),
    }
    if args.step == "count":
        for name, task in {"development": development, **tests}.items():
            queries = [e.query for e in task.entries] + [q.query for q in task.lookups]
            texts = {q.question for q in queries} | {t.question for q in queries for t in q.history}
            print(name, size(task), "texts", len(texts), "characters", sum(map(len, texts)))
        return

    local = args.model == "minilm"
    size_name = "" if args.development_size == FULL_SIZE else f"-{args.development_size}"
    run_name = f"{args.model}{size_name}"
    embedder = make_embedder(args)
    sizes: list[Embedder] = (
        [embedder] if local else [embedder, *(Truncated(embedder, d) for d in DIMENSIONS[1:])]
    )
    RESULTS.mkdir(exist_ok=True)
    frozen_path = RESULTS / f"{run_name}-frozen.json"
    if args.step == "develop":
        keys = CONTEXT_KEYS if local else FRUGAL_KEYS
        frozen = {
            "budget": BUDGET,
            "size": size(development),
            "runs": [develop(development, e, weights, keys) for e in sizes],
        }
        frozen_path.write_text(json.dumps(frozen, indent=2) + "\n")
        return

    frozen = json.loads(frozen_path.read_text())
    report = []
    for one, chosen in zip(sizes, frozen["runs"], strict=True):
        verifier = fit_verifier(development, VERIFIED_KEY, one, weights)
        report.append(
            {
                "embedder": one.name,
                **{n: held_out(t, one, verifier, chosen) for n, t in tests.items()},
            }
        )
    (RESULTS / f"{run_name}-test.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
