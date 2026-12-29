"""Measure passage retrieval for follow-up questions.

    python -m evaluation.retrieval develop
    python -m evaluation.retrieval test

`develop` chooses a retriever and writes it to results/retrieval-frozen.json.
"""

import argparse
import json
import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from evaluation.data import load_qrecc
from evaluation.run import RESULTS, interval
from semcache.embedders import MiniLM, StoredEmbedder
from semcache.keys import Query, normalize
from semcache.retrieval import Passage, PassageIndex, search_text, split

DEPTH = 10
HISTORY = (0, 1, 3, 20)
SEED = 13


@dataclass(frozen=True)
class Need:
    query: Query
    rewrite: str
    section: int
    start: int
    end: int
    reference: str

    def found_in(self, passage: Passage) -> bool:
        return (
            passage.section == self.section
            and passage.start < self.end
            and self.start < passage.end
        )


def load_quac(data: Path) -> tuple[list[Passage], dict[tuple[str, ...], list[dict[str, Any]]]]:
    """Passages of every section, and dialogues by their first three questions."""
    sections: dict[str, int] = {}
    passages: list[Passage] = []
    dialogues: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for name in ("train_v0.2.json", "val_v0.2.json"):
        for article in json.loads((data / "quac" / name).read_text())["data"]:
            paragraph = article["paragraphs"][0]
            text = paragraph["context"]
            if text not in sections:
                sections[text] = len(sections)
                title = f"{article['title']}: {article['section_title']}"
                passages.extend(split(text, title, sections[text]))
            opening = tuple(normalize(q["question"]) for q in paragraph["qas"][:3])
            dialogues[opening].append({"section": sections[text], "turns": paragraph["qas"]})
    return passages, dialogues


def load_needs(
    path: Path, dialogues: dict[tuple[str, ...], list[dict[str, Any]]], count: int
) -> list[Need]:
    rows: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in json.loads(path.read_text()):
        if row["Conversation_source"] == "quac":
            rows[row["Conversation_no"]][row["Turn_no"]] = row
    turns = {t.id: t for t in load_qrecc(path)}
    rng = random.Random(SEED)
    needs = []
    for number in sorted(rows):
        found = dialogues.get(
            tuple(normalize(rows[number][i]["Question"]) for i in (1, 2, 3) if i in rows[number]),
            [],
        )
        if len(found) != 1:
            continue
        choices = []
        # Compare the texts too, because QReCC skips some QuAC questions.
        for position, asked in enumerate(found[0]["turns"][1:], start=2):
            turn = turns.get(f"{path.stem}-{number}/{position}")
            answer = asked["orig_answer"]
            if (
                turn
                and normalize(turn.raw) == normalize(asked["question"])
                and answer["text"] != "CANNOTANSWER"
            ):
                choices.append((turn, answer))
        if choices:
            turn, answer = rng.choice(choices)
            start = answer["answer_start"]
            needs.append(
                Need(
                    Query(turn.raw, turn.history),
                    turn.rewrite,
                    found[0]["section"],
                    start,
                    start + len(answer["text"]),
                    answer["text"],
                )
            )
    rng.shuffle(needs)
    return needs[:count]


def first_hits(
    needs: Sequence[Need],
    index: PassageIndex,
    search: Callable[[str, int], list[int]],
    text: Callable[[Need], str],
) -> list[int]:
    """Rank of the first right passage for each need, or 0 if there is none."""
    ranks = []
    for need in needs:
        found = (index.passages[i] for i in search(text(need), DEPTH))
        ranks.append(next((r for r, p in enumerate(found, start=1) if need.found_in(p)), 0))
    return ranks


def describe(ranks: Sequence[int]) -> dict[str, Any]:
    rank = np.array(ranks)
    scores = {
        "recall_at_1": rank == 1,
        "recall_at_5": (rank > 0) & (rank <= 5),
        "mrr_at_10": np.where(rank > 0, 1 / np.maximum(rank, 1), 0.0),
    }
    draws = np.random.default_rng(0).integers(0, len(rank), (2000, len(rank)))
    out: dict[str, Any] = {}
    for name, value in scores.items():
        out[name] = round(float(value.mean()), 4)
        low, high = np.percentile(value[draws].mean(axis=1), [2.5, 97.5])
        out[f"{name}_95"] = [round(float(low), 4), round(float(high), 4)]
    return out


def difference(
    ours: npt.NDArray[np.float64], other: npt.NDArray[np.float64]
) -> dict[str, float | list[float]]:
    """Paired difference over the same questions, with its bootstrap interval."""
    gap = ours - other
    draws = np.random.default_rng(0).integers(0, len(gap), (2000, len(gap)))
    return {"mean": round(float(gap.mean()), 4), "mean_95": interval(gap[draws].mean(axis=1))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["develop", "test"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()

    passages, dialogues = load_quac(args.data)
    embedder = StoredEmbedder(
        MiniLM(args.data / "minilm"), args.data / "embeddings.sqlite", batch_size=4096
    )
    index = PassageIndex(passages, embedder)
    searches = {"BM25": index.by_words, "embeddings": index.by_meaning, "fused": index.fused}
    split_name, count = ("train", 1000) if args.step == "develop" else ("test", 2000)
    needs = load_needs(args.data / f"qrecc_{split_name}.json", dialogues, count)
    embedder.embed([search_text(n.query, h) for n in needs for h in HISTORY])

    scored = {}
    found = {}
    for name, search in searches.items():
        for turns in HISTORY:
            ranks = first_hits(needs, index, search, lambda n, t=turns: search_text(n.query, t))  # type: ignore[misc]
            method = f"{name}, {turns} earlier questions"
            scored[method] = describe(ranks)
            found[method] = np.array([0 < rank <= 5 for rank in ranks], dtype=np.float64)
    report: dict[str, Any] = {
        "passages": len(passages),
        "sections": len({p.section for p in passages}),
        "sections_with_an_answer": len({n.section for n in needs}),
        "questions": len(needs),
    }
    frozen = RESULTS / "retrieval-frozen.json"
    if args.step == "develop":
        report["best"] = max(scored, key=lambda n: scored[n]["recall_at_5"])
        report["methods"] = scored
        frozen.write_text(json.dumps(report, indent=2) + "\n")
        return
    best = json.loads(frozen.read_text())["best"]
    for name, search in searches.items():
        scored[f"{name}, human rewrite"] = describe(
            first_hits(needs, index, search, lambda n: n.rewrite)
        )
    turns = best.split(", ")[1]
    report |= {
        "chosen": best,
        "fused_minus_recall_at_5": {
            name: difference(found[best], found[f"{name}, {turns}"])
            for name in ("BM25", "embeddings")
        },
        "methods": scored,
    }
    (RESULTS / "retrieval-test.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
