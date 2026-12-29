import threading
from collections.abc import Sequence

import pytest
from conftest import WordHash

from semcache.cache import SemanticCache
from semcache.chat import NOT_FOUND, Assistant
from semcache.keys import JoinedTurns, Turn
from semcache.rag import Answer


class Scripted:
    def __init__(self, text: str = "") -> None:
        self.text = text
        self.calls: list[tuple[list[str], str]] = []

    def answer(self, history: Sequence[Turn], question: str) -> Answer:
        self.calls.append(([t.question for t in history], question))
        return Answer(self.text or f"answer {len(self.calls)}")


def assistant(answerer: Scripted, embedder: WordHash, **limits: int) -> Assistant:
    cache: SemanticCache[Answer] = SemanticCache(embedder, JoinedTurns(3), 0.99)
    return Assistant(answerer, cache, **limits)  # type: ignore[arg-type]


def test_sessions_keep_separate_histories_and_share_answers(embedder: WordHash) -> None:
    model = Scripted()
    chat = assistant(model, embedder)
    assert not chat.ask("a", "How does heat affect corn?").from_cache
    assert not chat.ask("a", "What about wheat?").from_cache
    # Same words in a new session, where they mean nothing yet.
    assert not chat.ask("b", "What about wheat?").from_cache
    assert model.calls[-1] == ([], "What about wheat?")
    # A third user repeats the first conversation.
    assert chat.ask("c", "How does heat affect corn?").from_cache
    repeat = chat.ask("c", "What about wheat?")
    assert repeat.from_cache and repeat.text == "answer 2"
    assert (chat.hits, chat.misses, len(model.calls)) == (2, 3, 3)


def test_a_failed_call_is_neither_cached_nor_remembered(embedder: WordHash) -> None:
    class Broken(Scripted):
        def answer(self, history: Sequence[Turn], question: str) -> Answer:
            super().answer(history, question)
            raise RuntimeError("provider is down")

    model = Broken()
    chat = assistant(model, embedder)
    for _ in range(2):
        with pytest.raises(RuntimeError):
            chat.ask("a", "Hello?")
    assert model.calls == [([], "Hello?")] * 2


def test_a_missing_source_is_not_cached(embedder: WordHash) -> None:
    chat = assistant(Scripted(NOT_FOUND), embedder)
    chat.ask("a", "Who won in 2031?")
    assert not chat.ask("b", "Who won in 2031?").from_cache


def test_old_sessions_and_turns_are_dropped(embedder: WordHash) -> None:
    model = Scripted()
    chat = assistant(model, embedder, max_sessions=1, max_turns=2)
    for question in ("one", "two", "three", "four"):
        chat.ask("a", question)
    assert model.calls[-1] == (["two", "three"], "four")
    chat.ask("b", "five")
    chat.ask("a", "six")
    assert model.calls[-1] == ([], "six")


def test_a_slow_answer_does_not_block_another_session(embedder: WordHash) -> None:
    started, release = threading.Event(), threading.Event()

    class Slow(Scripted):
        def answer(self, history: Sequence[Turn], question: str) -> Answer:
            if question == "slow":
                started.set()
                assert release.wait(5)
            return super().answer(history, question)

    chat = assistant(Slow(), embedder)
    slow = threading.Thread(target=chat.ask, args=("a", "slow"))
    slow.start()
    assert started.wait(5)
    other = threading.Thread(target=chat.ask, args=("b", "quick"))
    other.start()
    other.join(2)
    finished_first = not other.is_alive()
    release.set()
    slow.join(5)
    assert finished_first
