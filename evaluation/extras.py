"""Checks that explain the main result: paraphrases, traffic mix and speed.

python -m evaluation.extras
"""

import csv
import json
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from threadpoolctl import threadpool_limits

from evaluation.data import build_task
from evaluation.experiment import fit_verifier
from evaluation.metrics import Rates
from evaluation.run import DEVELOPMENT_SEED, RESULTS, VERIFIED, VERIFIED_KEY, development_turns
from semcache.cache import SemanticCache
from semcache.embedders import Embedder, MiniLM, StoredEmbedder
from semcache.keys import Query
from semcache.verifier import Verifier, WordWeights, features


def paraphrases(
    path: Path, embedder: Embedder, verifier: Verifier, similarity_threshold: float, verified: float
) -> dict[str, Any]:
    """Judge doctor-labeled question pairs with the thresholds frozen on QReCC."""
    with path.open(newline="") as file:
        pairs = [(r[1], r[2], r[3] == "1") for r in csv.reader(file)]
    left = embedder.embed([p[0] for p in pairs])
    right = embedder.embed([p[1] for p in pairs])
    similarity = (left * right).sum(axis=1)
    rows = [
        features(
            Query(a), [Query(b)], similarity[i : i + 1], similarity[i : i + 1], verifier.weights
        )
        for i, (a, b, _) in enumerate(pairs)
    ]
    score = verifier.score(np.concatenate(rows))
    same = np.array([p[2] for p in pairs])
    return {
        "same_pairs": int(same.sum()),
        "different_pairs": int((~same).sum()),
        "similarity": {
            "accepts_same": round(float((similarity >= similarity_threshold)[same].mean()), 4),
            "accepts_different": round(
                float((similarity >= similarity_threshold)[~same].mean()), 4
            ),
        },
        "verified": {
            "accepts_same": round(float((score >= verified)[same].mean()), 4),
            "accepts_different": round(float((score >= verified)[~same].mean()), 4),
        },
    }


def traffic_mix(scored: dict[str, float]) -> list[dict[str, float]]:
    found = Rates(scored["correct_hits"], scored["false_hits"], scored["wrong_entries"])
    return [
        {
            "repeat_share": share,
            "calls_avoided": round(found.calls_avoided(share), 4),
            "precision": round(found.precision(share), 4),
        }
        for share in (0.05, 0.1, 0.2, 0.3, 0.5)
    ]


def milliseconds(samples: list[float]) -> dict[str, float]:
    p50, p95 = np.percentile(np.array(samples) * 1000, [50, 95])
    return {"p50_ms": round(float(p50), 3), "p95_ms": round(float(p95), 3)}


def search_speed(dimensions: int, sizes: tuple[int, ...]) -> list[dict[str, Any]]:
    """Exact scan against HNSW on random unit vectors, one query at a time.

    Random vectors are a hard case for HNSW recall. Only the times and the
    size at which the two cross are used.
    """
    rng = np.random.default_rng(0)
    rows = []
    for size in sizes:
        vectors = rng.normal(size=(size, dimensions)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        queries = vectors[:200] + 0.01
        started = time.perf_counter()
        index = faiss.IndexHNSWFlat(dimensions, 32, faiss.METRIC_INNER_PRODUCT)
        index.add(vectors)
        built = time.perf_counter() - started
        scan, graph = [], []
        for query in queries:
            started = time.perf_counter()
            similarity = vectors @ query
            np.argpartition(-similarity, 10)[:10]
            scan.append(time.perf_counter() - started)
            started = time.perf_counter()
            index.search(query[None], 10)
            graph.append(time.perf_counter() - started)
        rows.append(
            {
                "entries": size,
                "scan": milliseconds(scan),
                "hnsw": milliseconds(graph),
                "hnsw_build_seconds": round(built, 1),
            }
        )
    return rows


def main() -> None:
    data = Path("data")
    frozen = json.loads((RESULTS / "minilm-frozen.json").read_text())["runs"][0]
    tested = json.loads((RESULTS / "minilm-test.json").read_text())[0]["qrecc_test"]["methods"]
    model = MiniLM(data / "minilm")
    embedder = StoredEmbedder(model, data / "embeddings.sqlite", batch_size=4096)
    turns = development_turns(data)
    development = build_task(turns, 3000, DEVELOPMENT_SEED)
    verifier = fit_verifier(
        development, VERIFIED_KEY, embedder, WordWeights.fit(t.rewrite for t in turns)
    )
    threshold = frozen["methods"][VERIFIED]["threshold"]

    cache: SemanticCache[str] = SemanticCache(
        embedder, VERIFIED_KEY, threshold, verifier, capacity=20_000
    )
    for entry in development.entries[:10_000]:
        cache.put(entry.query, "answer")
    lookups = []
    # Ten candidates are too few to share between threads. Without the limit,
    # starting the threads costs more than the trees.
    with threadpool_limits(1):
        for lookup in development.lookups[:1000]:
            embedder.embed([lookup.query.question])  # Time the lookup, not the model.
            started = time.perf_counter()
            cache.get(lookup.query)
            lookups.append(time.perf_counter() - started)
    embeds = []
    for lookup in development.lookups[:200]:
        started = time.perf_counter()
        model.embed([lookup.query.question])
        embeds.append(time.perf_counter() - started)

    report = {
        "medical_question_pairs": paraphrases(
            data / "mqp.csv",
            embedder,
            verifier,
            frozen["methods"][frozen["best_context_key"]]["threshold"],
            threshold,
        ),
        "traffic_mix_qrecc_test": traffic_mix(tested[VERIFIED]),
        "lookup_10000_entries": milliseconds(lookups),
        "minilm_embedding": milliseconds(embeds),
        "search_384_dimensions": search_speed(384, (1_000, 10_000, 100_000)),
    }
    (RESULTS / "extras.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
