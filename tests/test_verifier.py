import numpy as np

from semcache.keys import Query, Turn
from semcache.verifier import FEATURE_NAMES, WordWeights, features

WEIGHTS = WordWeights.fit(
    ["where was ada lovelace born", "where was alan turing born", "when was the war", "was it"]
)


def row(query: Query, entry: Query) -> dict[str, float]:
    one = np.array([0.5])
    return dict(zip(FEATURE_NAMES, features(query, [entry], one, one, WEIGHTS)[0], strict=True))


def test_history_explains_the_name_in_a_standalone_question() -> None:
    follow_up = Query("where was she born?", (Turn("who was ada lovelace?"),))
    same = row(Query("where was ada lovelace born?"), follow_up)
    other = row(Query("where was alan turing born?"), follow_up)
    assert same["words explained, higher"] == 1.0
    assert same["words explained, lower"] > other["words explained, lower"]


def test_order_of_the_two_questions_does_not_matter() -> None:
    a = Query("where was she born?", (Turn("who was ada lovelace?"),))
    b = Query("where was ada lovelace born?")
    assert row(a, b) == row(b, a)


def test_question_word_and_numbers_are_compared() -> None:
    base = Query("when was the 2014 final?")
    assert row(base, Query("where was the 2014 final?"))["same question word"] == 0
    assert row(base, Query("when was the 2018 final?"))["conflicting numbers"] == 1
    assert row(base, Query("when was the final?"))["conflicting numbers"] == 0


def test_lead_is_measured_against_the_best_other_entry() -> None:
    key = np.array([0.9, 0.7, 0.4])
    rows = features(Query("a"), [Query("a")] * 3, key, key, WEIGHTS)
    np.testing.assert_allclose(
        rows[:, FEATURE_NAMES.index("lead over next entry")], [0.2, -0.2, -0.5]
    )
