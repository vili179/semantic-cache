import numpy as np
import pytest
from conftest import WordHash

from semcache.cache import SemanticCache
from semcache.keys import JoinedTurns, Query, QuestionOnly, Turn, WeightedAverage

CORN = (Turn("What is the impact of climate change on corn yields?", "Lower yields."),)
RATES = (Turn("How do interest rates affect gold prices?", "They often move apart."),)


def make(embedder: WordHash, **options: object) -> SemanticCache:
    settings: dict[str, object] = {"key": QuestionOnly(), "threshold": 0.95, **options}
    return SemanticCache(embedder, **settings)  # type: ignore[arg-type]


def test_returns_a_stored_answer_for_the_same_question(embedder: WordHash) -> None:
    cache = make(embedder)
    cache.put(Query("Who wrote Dune?"), "Frank Herbert")
    hit = cache.get(Query("who wrote dune"))
    assert hit is not None and hit.answer == "Frank Herbert"
    assert cache.get(Query("Who directed Alien?")) is None


def test_question_only_key_confuses_two_conversations(embedder: WordHash) -> None:
    """The failure that context keys exist to prevent."""
    cache = make(embedder)
    cache.put(Query("What about wheat?", CORN), "Wheat yields fall too.")
    assert cache.get(Query("What about wheat?", RATES)) is not None


@pytest.mark.parametrize("key", [JoinedTurns(3), WeightedAverage(3, 0.5)])
def test_context_key_separates_two_conversations(embedder: WordHash, key: object) -> None:
    cache = make(embedder, key=key)
    cache.put(Query("What about wheat?", CORN), "Wheat yields fall too.")
    assert cache.get(Query("What about wheat?", RATES)) is None
    assert cache.get(Query("What about wheat?", CORN)) is not None


def test_scopes_never_share_answers(embedder: WordHash) -> None:
    cache = make(embedder)
    cache.put(Query("What is my balance?"), "12 dollars", scope="tenant-a")
    assert cache.get(Query("What is my balance?"), scope="tenant-b") is None
    assert cache.get(Query("What is my balance?")) is None
    assert cache.get(Query("What is my balance?"), scope="tenant-a") is not None


def test_evicts_the_least_recently_used_entry(embedder: WordHash) -> None:
    cache = make(embedder, capacity=2)
    cache.put(Query("alpha"), "1")
    cache.put(Query("bravo"), "2")
    assert cache.get(Query("alpha")) is not None
    cache.put(Query("charlie"), "3")
    assert len(cache) == 2
    assert cache.get(Query("bravo")) is None
    assert cache.get(Query("alpha")) is not None


def test_entries_expire(embedder: WordHash) -> None:
    now = [0.0]
    cache = make(embedder, ttl_seconds=60, clock=lambda: now[0])
    cache.put(Query("alpha"), "1")
    now[0] = 59
    assert cache.get(Query("alpha")) is not None
    now[0] = 61
    assert cache.get(Query("alpha")) is None
    assert len(cache) == 0


def test_every_entry_survives_growth_and_slot_reuse(embedder: WordHash) -> None:
    cache = make(embedder, capacity=150, threshold=0.999)
    for i in range(400):
        cache.put(Query(f"item{i} code{i * 7}"), str(i))
    assert len(cache) == 150
    found = [cache.get(Query(f"item{i} code{i * 7}")) for i in range(250, 400)]
    assert [h.answer for h in found if h] == [str(i) for i in range(250, 400)]


def test_a_new_turn_costs_one_new_embedding(embedder: WordHash) -> None:
    from semcache.embedders import StoredEmbedder

    cache = SemanticCache(StoredEmbedder(embedder), WeightedAverage(20, 0.35), 0.99)
    history = tuple(Turn(f"question {i}") for i in range(10))
    for i in range(10):
        cache.put(Query(history[i].question, history[:i]), "answer")
    before = len(embedder.texts)
    cache.get(Query("one more", history))
    assert len(embedder.texts) - before == 1


def test_rejects_a_useless_capacity(embedder: WordHash) -> None:
    with pytest.raises(ValueError, match="capacity"):
        make(embedder, capacity=0)


def test_truncated_vectors_keep_unit_length() -> None:
    from semcache.embedders import truncate, unit

    vectors = unit(np.random.default_rng(0).normal(size=(5, 64)).astype(np.float32))
    shorter = truncate(vectors, 16)
    assert shorter.shape == (5, 16)
    np.testing.assert_allclose(np.linalg.norm(shorter, axis=1), 1, atol=1e-6)
    with pytest.raises(ValueError, match="cannot keep"):
        truncate(vectors, 65)
