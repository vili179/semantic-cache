from collections.abc import Sequence

from conftest import WordHash
from fastapi.testclient import TestClient

from semcache.cache import SemanticCache
from semcache.chat import Assistant
from semcache.keys import JoinedTurns, Turn
from semcache.rag import Answer
from semcache.retrieval import Passage
from semcache.service import create_app


class Fake:
    def answer(self, history: Sequence[Turn], question: str) -> Answer:
        if question == "fail":
            raise RuntimeError("key=secret was refused")
        return Answer("Yields fall [1].", (Passage("Corn", "Heat hurts corn.", 0, 0),))


def client(embedder: WordHash) -> TestClient:
    cache: SemanticCache[Answer] = SemanticCache(embedder, JoinedTurns(3), 0.99)
    return TestClient(create_app(Assistant(Fake(), cache)))


def test_a_repeat_comes_from_the_cache_with_its_sources(embedder: WordHash) -> None:
    http = client(embedder)
    replies = [
        http.post("/chat", json={"session_id": s, "message": "Does heat hurt corn?"}).json()
        for s in ("a", "b")
    ]
    assert [r["from_cache"] for r in replies] == [False, True]
    assert (
        replies[0]["sources"]
        == replies[1]["sources"]
        == [{"title": "Corn", "text": "Heat hurts corn."}]
    )
    assert http.get("/stats").json() == {"hits": 1, "misses": 1, "entries": 1}


def test_provider_details_stay_out_of_the_reply(embedder: WordHash) -> None:
    response = client(embedder).post("/chat", json={"session_id": "a", "message": "fail"})
    assert response.status_code == 502
    assert "secret" not in response.text


def test_invalid_messages_are_refused(embedder: WordHash) -> None:
    http = client(embedder)
    for body in ({"session_id": "a", "message": "  "}, {"session_id": "", "message": "hi"}, {}):
        assert http.post("/chat", json=body).status_code == 422
