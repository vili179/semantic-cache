from collections.abc import Sequence

import httpx
import pytest
from conftest import WordHash

from semcache.cache import SemanticCache
from semcache.chat import Assistant, GeminiChat
from semcache.keys import JoinedTurns, Turn


class Scripted:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], str]] = []

    def answer(self, history: Sequence[Turn], question: str) -> str:
        self.calls.append(([t.question for t in history], question))
        return f"answer {len(self.calls)}"


def test_sessions_keep_separate_histories_and_share_answers(embedder: WordHash) -> None:
    model = Scripted()
    chat = Assistant(model, SemanticCache(embedder, JoinedTurns(3), 0.99))
    assert not chat.ask("a", "How does heat affect corn?").from_cache
    assert not chat.ask("a", "What about wheat?").from_cache
    # Same words in a new session, where they mean nothing yet.
    assert not chat.ask("b", "What about wheat?").from_cache
    assert model.calls[-1] == ([], "What about wheat?")
    # A third user repeats the first conversation.
    assert chat.ask("c", "How does heat affect corn?").from_cache
    repeat = chat.ask("c", "What about wheat?")
    assert repeat.from_cache and repeat.text == "answer 2"
    assert len(model.calls) == 3


def test_a_failed_call_is_neither_cached_nor_remembered(embedder: WordHash) -> None:
    class Broken(Scripted):
        def answer(self, history: Sequence[Turn], question: str) -> str:
            super().answer(history, question)
            raise RuntimeError("provider is down")

    model = Broken()
    chat = Assistant(model, SemanticCache(embedder, JoinedTurns(3), 0.99))
    for _ in range(2):
        with pytest.raises(RuntimeError):
            chat.ask("a", "Hello?")
    assert model.calls == [([], "Hello?")] * 2


def test_gemini_chat_refuses_an_empty_answer() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"candidates": [{}]}))
    chat = GeminiChat(api_key="test", client=httpx.Client(transport=transport))
    with pytest.raises(ValueError, match="no text"):
        chat.answer([], "Hello?")
