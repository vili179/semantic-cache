"""The evaluation decides the claims in the README, so it is tested too."""

import json
from pathlib import Path

import numpy as np
import pytest

from evaluation.answers import summarize_review
from evaluation.data import (
    Entry,
    LabeledTurn,
    Lookup,
    Task,
    build_task,
    load_qrecc,
    usable,
    without_pages,
)
from evaluation.metrics import (
    Outcomes,
    Rates,
    bootstrap,
    choose_threshold,
    rates,
    threshold_for_false_hits,
)
from evaluation.words import bm25, by_words, rare_words
from semcache.keys import Query, Turn, normalize
from semcache.verifier import WordWeights


def conversation(name: str, turns: int = 5) -> list[LabeledTurn]:
    history: tuple[Turn, ...] = ()
    made = []
    for n in range(1, turns + 1):
        raw = f"and part {n}?" if history else f"what is {name}?"
        made.append(LabeledTurn(name, n, raw, f"what is part {n} of {name}?", history, f"p/{name}"))
        history += (Turn(raw, "yes"),)
    return made


def results(similarity: list[float], correct: list[int], repeat: list[int]) -> Outcomes:
    return Outcomes(
        np.array(similarity),
        np.array(correct, dtype=bool),
        np.array(repeat, dtype=bool),
        np.array([str(i // 2) for i in range(len(repeat))]),
        np.zeros(len(repeat), dtype=np.int64),
    )


def test_new_questions_never_appear_in_the_cache() -> None:
    turns = [t for i in range(40) for t in conversation(f"topic{i}")]
    task = build_task(turns, None, seed=1)
    cached = {e.turn for e in task.entries}
    raw_by_conversation = {
        (e.turn.split("/")[0], text)
        for e in task.entries
        for text in [e.query.question, *(t.question for t in e.query.history)]
    }
    assert len(task.lookups) == 80
    for lookup in task.lookups:
        assert (lookup.turn in cached) == lookup.repeat
        if not lookup.repeat:
            number = lookup.turn.split("/")[1]
            assert (lookup.conversation, f"and part {number}?") not in raw_by_conversation


def test_a_repeat_is_asked_in_the_other_form() -> None:
    turns = [t for i in range(10) for t in conversation(f"topic{i}")]
    task = build_task(turns, None, seed=1)
    entries = {e.turn: e.query for e in task.entries}
    for lookup in task.lookups:
        if lookup.repeat:
            assert bool(lookup.query.history) != bool(entries[lookup.turn].history)


def test_qrecc_history_uses_what_the_user_typed(tmp_path: Path) -> None:
    row = {"Conversation_no": 1, "Answer": "yes", "Answer_URL": "http://x/page#part"}
    rows = [
        {**row, "Turn_no": 2, "Question": "where?", "Rewrite": "where was Ada born?"},
        {**row, "Turn_no": 1, "Question": "who was she?", "Rewrite": "who was Ada?"},
        {**row, "Turn_no": 3, "Question": "when?", "Rewrite": "when was Ada born?"},
    ]
    path = tmp_path / "qrecc_test.json"
    path.write_text(json.dumps(rows))
    last = load_qrecc(path)[-1]
    assert [t.question for t in last.history] == ["who was Ada?", "where?"]
    assert last.page == "http://x/page"


def test_unclear_and_shared_turns_are_dropped() -> None:
    a, b = conversation("alpha"), conversation("bravo")
    copy = LabeledTurn("bravo", 9, "x?", a[0].rewrite, ())
    vague = LabeledTurn("bravo", 10, "more?", "what else is in this article?", ())
    kept = usable([*a, *b, copy, vague])
    assert a[0] not in kept and copy not in kept and vague not in kept
    assert len(kept) == 9
    assert {t.conversation for t in without_pages([*a, *b], {"p/alpha"})} == {"bravo"}


def test_rates_count_wrong_answers_apart_from_correct_ones() -> None:
    result = results([0.9, 0.9, 0.9, 0.1], [1, 0, 0, 0], [1, 0, 1, 0])
    assert rates(result, 0.5) == Rates(correct_hits=0.5, false_hits=0.5, wrong_entries=0.5)


def test_precision_falls_when_repeats_are_rare() -> None:
    scored = Rates(correct_hits=0.6, false_hits=0.02, wrong_entries=0.0)
    assert scored.precision(0.5) == pytest.approx(0.3 / 0.31)
    assert scored.precision(0.05) == pytest.approx(0.03 / 0.049)


def test_threshold_is_the_lowest_one_within_the_budget() -> None:
    result = results([0.9, 0.2, 0.8, 0.7, 0.6, 0.1], [1, 0, 1, 0, 1, 0], [1, 0, 1, 0, 1, 0])
    assert choose_threshold(result, budget=0.0) == 0.8
    assert choose_threshold(result, budget=0.34) == 0.6


def test_threshold_rejects_everything_when_the_top_score_is_wrong() -> None:
    result = results([0.9, 0.95], [1, 0], [1, 0])
    assert rates(result, choose_threshold(result, 0.0)) == Rates(0, 0, 0)


def test_bootstrap_centers_on_the_estimate() -> None:
    rng = np.random.default_rng(0)
    repeat = [1, 0] * 400
    score = [float(v) for v in rng.random(800)]
    result = results(score, repeat, repeat)
    drawn = bootstrap(result, 0.5)
    assert drawn[:, 0].mean() == pytest.approx(rates(result, 0.5).correct_hits, abs=0.005)


def test_normalize_ignores_case_and_punctuation() -> None:
    assert normalize("  What's   NEW? ") == "what s new"


def test_equal_false_hits_spends_no_more_than_the_limit() -> None:
    result = results([0.9, 0.8, 0.7, 0.6, 0.5, 0.4], [1, 0, 1, 0, 1, 0], [1, 0, 1, 0, 1, 0])
    assert rates(result, threshold_for_false_hits(result, 0.0)).correct_hits == pytest.approx(1 / 3)
    third = rates(result, threshold_for_false_hits(result, 1 / 3))
    assert third.false_hits == pytest.approx(1 / 3)
    assert third.correct_hits == pytest.approx(2 / 3)
    assert rates(result, threshold_for_false_hits(result, 1.0)).correct_hits == 1


def test_word_baselines_prefer_the_entry_about_the_same_person() -> None:
    ada, alan = (Turn("who was ada lovelace?"),), (Turn("who was alan turing?"),)
    task = Task(
        entries=[
            Entry("alan", Query("where was he born?", alan)),
            Entry("ada", Query("where was she born?", ada)),
        ],
        lookups=[Lookup("c", "ada", Query("where was ada lovelace born?"), True)],
    )
    weights = WordWeights.fit(["where was it", "where was he", "who was she", "born free"])
    for score in (bm25, rare_words):
        assert by_words(task, score, weights).correct[0]


def test_rare_words_distrusts_small_talk() -> None:
    small_talk = Query("anything else?", (Turn("who was ada lovelace?"),))
    named = Query("where was ada lovelace born?")
    task = Task(
        entries=[Entry("a", Query("anything else?", (Turn("what is gold?"),))), Entry("b", named)],
        lookups=[Lookup("c", "x", small_talk, False), Lookup("d", "b", named, True)],
    )
    weights = WordWeights.fit(["anything else"] * 50 + ["where was it born"] * 5)
    generic, specific = by_words(task, rare_words, weights).similarity
    assert generic < specific


def test_review_counts_only_answers_that_were_given() -> None:
    marks = {"not_supported": [2], "differs_from_reference": [2, 5]}

    report = summarize_review([0, 2, 5, 7], marks)

    assert (report["answers_read"], report["supported"], report["agrees"]) == (4, 3, 2)
    with pytest.raises(ValueError, match="never given"):
        summarize_review([0, 5, 7], marks)
