"""Compare answers with and without retrieved passages.

    python -m evaluation.answers prepare   # writes prompts.json, no key needed
    python -m evaluation.answers grade     # reads answers.json

A separate script sends the prompts, so that they can go out from the machine
that holds the key and within a free daily quota. The support and agreement marks
were made by reading each answer and are kept in results/answer-review.json.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.retrieval import load_needs, load_quac
from evaluation.run import RESULTS, interval
from semcache.embedders import MiniLM, StoredEmbedder
from semcache.keys import normalize
from semcache.rag import INSTRUCTIONS, NOT_FOUND, build_prompt
from semcache.retrieval import PassageIndex, search_text

QUESTIONS = 100
WITHOUT = "Answer the last question. Keep the answer under 80 words."


def prepare(data: Path, folder: Path) -> None:
    passages, dialogues = load_quac(data)
    embedder = StoredEmbedder(MiniLM(data / "minilm"), data / "embeddings.sqlite", batch_size=4096)
    index = PassageIndex(passages, embedder)
    common = Counter(word for p in passages for word in normalize(p.text).split())
    ignored = {word for word, _ in common.most_common(100)}
    rows = []
    for need in load_needs(data / "qrecc_test.json", dialogues, 2000)[:QUESTIONS]:
        found = [passages[i] for i in index.fused(search_text(need.query, 20), 5)]
        rows.append(
            {
                "found": any(need.found_in(p) for p in found),
                "reference": sorted(set(normalize(need.reference).split()) - ignored),
                "retrieved": {"prompt": build_prompt(need.query, found), "system": INSTRUCTIONS},
                "conversation": {"prompt": build_prompt(need.query, []), "system": WITHOUT},
            }
        )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "prompts.json").write_text(json.dumps(rows))


def summarize_review(attempted: list[int], marks: dict[str, Any]) -> dict[str, Any]:
    """Share of the attempted answers without a mark, for each kind of mark."""
    draws = np.random.default_rng(0).integers(0, len(attempted), (2000, len(attempted)))
    report: dict[str, Any] = {"answers_read": len(attempted)}
    for name, mark in (("supported", "not_supported"), ("agrees", "differs_from_reference")):
        if stray := set(marks[mark]) - set(attempted):
            raise ValueError(f"{mark} lists answers that were never given: {sorted(stray)}")
        good = np.array([i not in marks[mark] for i in attempted])
        report[name] = int(good.sum())
        report[f"{name}_95"] = interval(good[draws].mean(axis=1))
    return report


def grade(folder: Path) -> dict[str, Any]:
    rows = json.loads((folder / "prompts.json").read_text())
    answers: dict[str, str] = json.loads((folder / "answers.json").read_text())
    scores, attempted, refused = [], [], {True: [0, 0], False: [0, 0]}
    for i, row in enumerate(rows):
        pair = [answers.get(f"{i}/{arm}") for arm in ("retrieved", "conversation")]
        if None in pair or not row["reference"]:
            continue
        words = set(row["reference"])
        scores.append([len(words & set(normalize(a or "").split())) / len(words) for a in pair])
        declined = (pair[0] or "").strip() == NOT_FOUND
        if not declined:
            attempted.append(i)
        refused[row["found"]][0] += declined
        refused[row["found"]][1] += 1
    score = np.array(scores)
    draws = np.random.default_rng(0).integers(0, len(score), (2000, len(score)))
    means = score[draws].mean(axis=1)
    return {
        "questions": len(rows),
        "answered_both_ways": len(score),
        "failed_calls": 2 * len(rows) - len(answers),
        "reference_words_with_passages": round(float(score[:, 0].mean()), 4),
        "reference_words_without": round(float(score[:, 1].mean()), 4),
        "difference_95": interval(means[:, 0] - means[:, 1]),
        "said_not_found_when_passage_was_right": refused[True],
        "said_not_found_when_passage_was_missing": refused[False],
        "review": summarize_review(
            attempted, json.loads((RESULTS / "answer-review.json").read_text())
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "grade"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--folder", type=Path, default=Path("data/answers"))
    args = parser.parse_args()
    if args.step == "prepare":
        prepare(args.data, args.folder)
        return
    report = grade(args.folder)
    (RESULTS / "answers.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
