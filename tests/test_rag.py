import itertools
import json

import httpx
import pytest
from conftest import WordHash

from semcache.keys import Query, Turn
from semcache.rag import GeminiWriter, Rag
from semcache.retrieval import BM25, Passage, PassageIndex, search_text, split


def passages(*texts: str) -> list[Passage]:
    return [Passage("Title", text, i, 0) for i, text in enumerate(texts)]


def test_split_covers_the_text_and_repeats_one_sentence() -> None:
    text = " ".join(f"Sentence number {i} has six words." for i in range(40))
    parts = split(text, "T", section=7, target_words=30)
    assert parts[0].start == 0 and parts[-1].end == len(text)
    for part in parts:
        assert text[part.start : part.end] == part.text
        assert part.section == 7
    for before, after in itertools.pairwise(parts):
        assert before.start < after.start < before.end


def test_split_always_moves_forward_on_a_long_sentence() -> None:
    text = "word " * 300 + "end. " + "word " * 300 + "end."
    assert [p.start for p in split(text, "T", 0, target_words=50)] == [0, text.index("end. ") + 5]


def test_bm25_prefers_rare_words() -> None:
    scores = BM25(["the cat sat", "the dog sat", "the axolotl sat"]).score("the axolotl")
    assert scores.argmax() == 2
    assert BM25(["a b"]).score("unknown").tolist() == [0.0]


def test_fusion_ranks_first_what_both_searches_find(embedder: WordHash) -> None:
    index = PassageIndex(
        passages("corn yields fall in hot summers", "gold prices rise", "wheat and corn"), embedder
    )
    assert index.fused("corn yields in hot summers", 1) == [0]
    assert len(index.fused("corn", 10)) == 3


def test_search_text_uses_only_recent_questions() -> None:
    query = Query("and wheat?", (Turn("gold?", "secret"), Turn("corn?", "secret")))
    assert search_text(query, 0) == "and wheat?"
    assert search_text(query, 1) == "corn?\nand wheat?"


def test_rag_sends_the_passages_and_returns_them_as_sources(embedder: WordHash) -> None:
    prompts: list[str] = []

    class Writer:
        def write(self, prompt: str, instructions: str) -> str:
            prompts.append(prompt)
            return "Yields fall [1]."

    index = PassageIndex(passages("corn yields fall", "gold prices rise"), embedder)
    answer = Rag(index, Writer(), passages=1).answer((Turn("corn yields?", "ok"),), "why?")
    assert [p.text for p in answer.sources] == ["corn yields fall"]
    assert "[1] Title\ncorn yields fall" in prompts[0]
    assert prompts[0].endswith("User: corn yields?\nAssistant: ok\nUser: why?")


def writer(*replies: httpx.Response) -> GeminiWriter:
    queue = list(replies)
    client = httpx.Client(transport=httpx.MockTransport(lambda _: queue.pop(0)))
    return GeminiWriter(api_key="secret", client=client, sleep=lambda _: None)


def reply(text: str, reason: str = "STOP") -> httpx.Response:
    body = {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": reason}]}
    return httpx.Response(200, content=json.dumps(body))


def test_writer_retries_a_rate_limit() -> None:
    assert writer(httpx.Response(429), reply("fine")).write("p", "i") == "fine"


@pytest.mark.parametrize(
    "bad", [reply(""), reply("half an ans", "MAX_TOKENS"), httpx.Response(200, json={})]
)
def test_writer_rejects_an_incomplete_answer(bad: httpx.Response) -> None:
    with pytest.raises(ValueError, match="no complete answer"):
        writer(bad).write("p", "i")
