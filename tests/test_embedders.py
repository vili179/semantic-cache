import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pytest
from conftest import WordHash

from semcache.embedders import Gemini, RateLimited, StoredEmbedder


def gemini(handler: object, **options: object) -> Gemini:
    client = httpx.Client(transport=httpx.MockTransport(handler))  # type: ignore[arg-type]
    return Gemini(api_key="secret", client=client, sleep=lambda _: None, **options)  # type: ignore[arg-type]


def test_gemini_sends_one_request_per_text_and_keeps_the_key_out_of_the_url() -> None:
    seen: list[httpx.Request] = []

    def reply(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        count = len(json.loads(request.content)["requests"])
        return httpx.Response(200, json={"embeddings": [{"values": [3.0, 4.0]}] * count})

    vectors = gemini(reply, batch_size=2).embed(["a", "b", "c"])
    np.testing.assert_allclose(vectors, [[0.6, 0.8]] * 3, atol=1e-6)
    assert [len(json.loads(r.content)["requests"]) for r in seen] == [2, 1]
    assert all("secret" not in str(r.url) for r in seen)


def test_gemini_retries_a_rate_limit_then_gives_up() -> None:
    calls = 0

    def reply(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429)

    with pytest.raises(RateLimited):
        gemini(reply, retries=2).embed(["a"])
    assert calls == 3


def test_gemini_rejects_a_short_batch() -> None:
    """One merged vector for two texts would silently poison the cache."""
    one = httpx.Response(200, json={"embeddings": [{"values": [1.0]}]})
    with pytest.raises(ValueError, match="sent 2 texts, got 1"):
        gemini(lambda _: one).embed(["a", "b"])


def test_stored_vectors_survive_a_restart(tmp_path: Path, embedder: WordHash) -> None:
    path = tmp_path / "store.sqlite"
    first = StoredEmbedder(embedder, path).embed(["alpha", "bravo", "alpha"])
    second = StoredEmbedder(embedder, path).embed(["alpha", "bravo", "alpha"])
    np.testing.assert_array_equal(first, second)
    assert embedder.texts == ["alpha", "bravo"]


def test_threads_can_share_one_store(embedder: WordHash) -> None:
    """Two users at once used to crash the service."""
    store = StoredEmbedder(embedder)

    def ask(user: int) -> None:
        for turn in range(100):
            store.embed([f"user {user} turn {turn}", f"shared {turn}"])

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(ask, range(8)))
    assert not store.missing(["user 7 turn 99", "shared 0"])
