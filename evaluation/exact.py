"""Ask every cached question again, word for word: python -m evaluation.exact"""

import json
from pathlib import Path

import joblib

from evaluation.data import build_task, load_qrecc, usable
from evaluation.run import RESULTS, TEST_SEED, VERIFIED_KEY
from semcache.cache import SemanticCache
from semcache.embedders import MiniLM, StoredEmbedder


def main() -> None:
    data = Path("data")
    embedder = StoredEmbedder(MiniLM(data / "minilm"), data / "embeddings.sqlite", batch_size=4096)
    settings = joblib.load("artifacts/verifier.joblib")
    task = build_task(usable(load_qrecc(data / "qrecc_test.json")), 2000, TEST_SEED)
    report: dict[str, int] = {}
    for name, exact in (("verifier_only", False), ("with_exact_step", True)):
        cache: SemanticCache[str] = SemanticCache(
            embedder,
            VERIFIED_KEY,
            settings["threshold"],
            settings["verifier"],
            capacity=len(task.entries),
            exact=exact,
        )
        for entry in task.entries:
            cache.put(entry.query, entry.turn)
        asked = task.entries[:: len(task.entries) // 1000]
        hits = [(entry.turn, cache.get(entry.query)) for entry in asked]
        report["repeats"] = len(asked)
        report[f"{name}_right"] = sum(h is not None and h.answer == t for t, h in hits)
        report[f"{name}_wrong"] = sum(h is not None and h.answer != t for t, h in hits)
        if exact:
            found = [cache.get(q.query) for q in task.lookups]
            report["test_lookups"] = len(found)
            report["test_lookups_answered_by_exact_step"] = sum(
                h is not None and h.score == 1.0 for h in found
            )
    (RESULTS / "exact.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
