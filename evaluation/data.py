"""Build labeled cache lookups from public conversation datasets."""

import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urldefrag

from semcache.keys import Query, Turn, normalize

# These rewrites still need a document that the reader cannot see.
_NOT_STANDALONE = re.compile(r"\b(this|the) (article|passage|section|text)\b", re.IGNORECASE)


@dataclass(frozen=True)
class LabeledTurn:
    conversation: str
    number: int
    raw: str
    rewrite: str
    history: tuple[Turn, ...]
    page: str = ""
    machine_rewrite: str = ""

    @property
    def id(self) -> str:
        return f"{self.conversation}/{self.number}"

    def follow_up(self) -> Query:
        return Query(self.raw, self.history)

    def standalone(self) -> Query:
        return Query(self.rewrite)


@dataclass(frozen=True)
class Entry:
    turn: str
    query: Query


@dataclass(frozen=True)
class Lookup:
    conversation: str
    turn: str
    query: Query
    repeat: bool
    machine_rewrite: str = ""


@dataclass(frozen=True)
class Task:
    entries: list[Entry]
    lookups: list[Lookup]


def load_qrecc(path: Path) -> list[LabeledTurn]:
    conversations: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in json.loads(path.read_text()):
        conversations[row["Conversation_no"]].append(row)
    turns = []
    for number, rows in conversations.items():
        history: list[Turn] = []
        for row in sorted(rows, key=lambda r: int(str(r["Turn_no"]))):
            # QuAC annotators saw the topic on screen, so an opening question may
            # never name it. A chatbot user would have to.
            raw = str(row["Question"] if history else row["Rewrite"])
            turns.append(
                LabeledTurn(
                    conversation=f"{path.stem}-{number}",
                    number=int(str(row["Turn_no"])),
                    raw=raw,
                    rewrite=str(row["Rewrite"]),
                    history=tuple(history),
                    page=urldefrag(str(row["Answer_URL"])).url,
                )
            )
            history.append(Turn(raw, str(row["Answer"])))
    return turns


def load_cast(folder: Path) -> list[LabeledTurn]:
    """CAsT 2020 to 2022. The 2020 files give no answer text, only passage ids."""
    files = {
        "2020": "2020/2020_manual_evaluation_topics_v1.0.json",
        "2021": "2021/2021_manual_evaluation_topics_v1.0.json",
        "2022": "2022/2022_evaluation_topics_flattened_duplicated_v1.0.json",
    }
    turns = []
    seen: set[str] = set()
    for year, name in files.items():
        for topic in json.loads((folder / name).read_text()):
            history: list[Turn] = []
            for position, row in enumerate(topic["turn"], start=1):
                raw = row.get("raw_utterance") or row["utterance"]
                # The 2022 file repeats the shared start of every branch.
                identity = f"{year}-{str(topic['number']).split('_')[0]}-{row['number']}"
                if identity not in seen:
                    seen.add(identity)
                    turns.append(
                        LabeledTurn(
                            conversation=f"cast{year}-{str(topic['number']).split('_')[0]}",
                            number=len(seen) if year == "2022" else position,
                            raw=raw,
                            rewrite=row["manual_rewritten_utterance"],
                            history=tuple(history),
                            machine_rewrite=row.get("automatic_rewritten_utterance", ""),
                        )
                    )
                history.append(Turn(raw, row.get("passage") or row.get("response") or ""))
    return turns


def usable(turns: Iterable[LabeledTurn]) -> list[LabeledTurn]:
    """Drop turns whose label is unclear."""
    kept = [
        t for t in turns if t.rewrite.strip() and not _NOT_STANDALONE.search(f"{t.raw} {t.rewrite}")
    ]
    rewrites = Counter(normalize(t.rewrite) for t in kept)
    return [t for t in kept if rewrites[normalize(t.rewrite)] == 1]


def without_pages(turns: Sequence[LabeledTurn], pages: set[str]) -> list[LabeledTurn]:
    """Drop every conversation that shares a source page with `pages`."""
    shared = {t.conversation for t in turns if t.page and t.page in pages}
    return [t for t in turns if t.conversation not in shared]


def build_task(turns: Sequence[LabeledTurn], conversations: int | None, seed: int) -> Task:
    """One repeat and one new lookup per conversation, against one shared cache.

    Both targets are true follow-ups: their rewrite differs from what the user
    typed. Other turns would let the exact-match baseline look better than it
    is on the multi-turn problem.
    """
    grouped: dict[str, list[LabeledTurn]] = defaultdict(list)
    for turn in turns:
        grouped[turn.conversation].append(turn)
    rng = random.Random(seed)
    names = sorted(grouped)
    rng.shuffle(names)

    entries: list[Entry] = []
    lookups: list[Lookup] = []
    used = 0
    for name in names:
        targets = [
            t for t in grouped[name] if t.history and normalize(t.raw) != normalize(t.rewrite)
        ]
        if len(targets) < 2:
            continue
        repeat, new = sorted(rng.sample(targets, 2), key=lambda t: t.number)
        cache_follow_ups = used % 2 == 0
        for turn in grouped[name]:
            # Later turns quote the new question in their history, which would
            # mean that it had been asked before.
            if turn.number < new.number:
                query = turn.follow_up() if cache_follow_ups else turn.standalone()
                entries.append(Entry(turn.id, query))
        for turn in (repeat, new):
            lookups.append(
                Lookup(
                    conversation=name,
                    turn=turn.id,
                    query=turn.standalone() if cache_follow_ups else turn.follow_up(),
                    repeat=turn is repeat,
                    machine_rewrite="" if cache_follow_ups else turn.machine_rewrite,
                )
            )
        used += 1
        if used == conversations:
            break
    return Task(entries, lookups)
