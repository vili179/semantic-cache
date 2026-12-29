"""Text embedding models behind one small interface."""

import os
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import httpx
import numpy as np
import numpy.typing as npt

Vectors = npt.NDArray[np.float32]


class Embedder(Protocol):
    @property
    def name(self) -> str: ...

    def embed(self, texts: Sequence[str]) -> Vectors:
        """Return one unit-length row per text."""
        ...


def unit(vectors: Vectors) -> Vectors:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.asarray(vectors / np.maximum(norms, 1e-12), dtype=np.float32)


def truncate(vectors: Vectors, dimensions: int) -> Vectors:
    """Keep the leading dimensions of a Matryoshka embedding.

    The shorter vectors are no longer unit length, so an inner product would
    not equal cosine similarity without the second normalization.
    """
    if not 0 < dimensions <= vectors.shape[1]:
        raise ValueError(f"cannot keep {dimensions} of {vectors.shape[1]} dimensions")
    return unit(vectors[:, :dimensions])


class MiniLM:
    """all-MiniLM-L6-v2 on CPU, for development without an API key."""

    name = "all-MiniLM-L6-v2"

    def __init__(self, folder: Path, batch_size: int = 64, max_tokens: int = 256) -> None:
        import onnxruntime
        from tokenizers import Tokenizer

        self._session = onnxruntime.InferenceSession(
            str(folder / "model.onnx"), providers=["CPUExecutionProvider"]
        )
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        # The newest text is at the end of a conversation, so cut from the front.
        self._tokenizer.enable_truncation(max_tokens, direction="left")
        self._tokenizer.enable_padding()
        self._batch_size = batch_size

    def embed(self, texts: Sequence[str]) -> Vectors:
        # Similar lengths share a batch, which keeps padding small.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for start in range(0, len(order), self._batch_size):
            rows = order[start : start + self._batch_size]
            encoded = self._tokenizer.encode_batch([texts[i] for i in rows])
            mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
            hidden = self._session.run(
                None,
                {
                    "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
                    "attention_mask": mask,
                    "token_type_ids": np.zeros_like(mask),
                },
            )[0]
            weights = mask[..., None].astype(np.float32)
            out[rows] = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
        return unit(out)


class RateLimited(RuntimeError):
    """The provider still refuses after the allowed retries."""


class Gemini:
    """Gemini embeddings over REST, always requested at full size."""

    _URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        model: str = "gemini-embedding-2",
        api_key: str | None = None,
        batch_size: int = 50,
        retries: int = 5,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.name = model
        self._key = api_key or os.environ["GEMINI_API_KEY"]
        self._batch_size = batch_size
        self._retries = retries
        self._client = client or httpx.Client(timeout=60)
        self._sleep = sleep

    def _request(self, text: str) -> dict[str, Any]:
        request: dict[str, Any] = {"model": f"models/{self.name}"}
        if self.name == "gemini-embedding-001":
            request["taskType"] = "SEMANTIC_SIMILARITY"
        else:
            # Newer models read the task from the text and ignore taskType.
            text = f"task: sentence similarity | query: {text}"
        request["content"] = {"parts": [{"text": text}]}
        return request

    def _post(self, batch: Sequence[str]) -> list[list[float]]:
        for attempt in range(self._retries + 1):
            response = self._client.post(
                f"{self._URL}/{self.name}:batchEmbedContents",
                headers={"x-goog-api-key": self._key},
                json={"requests": [self._request(t) for t in batch]},
            )
            if response.status_code not in (429, 500, 503):
                response.raise_for_status()
                rows = [e["values"] for e in response.json()["embeddings"]]
                if len(rows) != len(batch):
                    raise ValueError(f"sent {len(batch)} texts, got {len(rows)} embeddings")
                return rows
            if attempt < self._retries:
                self._sleep(min(60.0, 5.0 * 2**attempt))
        raise RateLimited(f"{self.name} answered {response.status_code} {self._retries + 1} times")

    def embed(self, texts: Sequence[str]) -> Vectors:
        rows: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            rows.extend(self._post(texts[start : start + self._batch_size]))
        return unit(np.asarray(rows, dtype=np.float32))


class StoredEmbedder:
    """Remember embeddings in SQLite, so that no text is paid for twice.

    Each batch is committed on its own. A run that hits a daily quota can stop
    and continue the next day.

    Threads share one SQLite connection, so every statement takes the lock.
    Embedding runs outside it.
    """

    def __init__(self, inner: Embedder, path: Path | str = ":memory:", batch_size: int = 50):
        self.name = inner.name
        self._inner = inner
        self._batch_size = batch_size
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS embedding"
            " (model TEXT, text TEXT, vector BLOB, PRIMARY KEY (model, text))"
        )

    def missing(self, texts: Sequence[str]) -> list[str]:
        return [t for t in dict.fromkeys(texts) if self._read(t) is None]

    def _read(self, text: str) -> bytes | None:
        with self._lock:
            row = self._db.execute(
                "SELECT vector FROM embedding WHERE model = ? AND text = ?", (self.name, text)
            ).fetchone()
        return None if row is None else row[0]

    def embed(self, texts: Sequence[str]) -> Vectors:
        missing = self.missing(texts)
        for start in range(0, len(missing), self._batch_size):
            batch = missing[start : start + self._batch_size]
            vectors = self._inner.embed(batch)
            with self._lock, self._db:
                self._db.executemany(
                    "INSERT OR REPLACE INTO embedding VALUES (?, ?, ?)",
                    [(self.name, t, v.tobytes()) for t, v in zip(batch, vectors, strict=True)],
                )
        blobs = [self._read(t) for t in texts]
        return np.stack([np.frombuffer(b, dtype=np.float32) for b in blobs if b is not None])


class Truncated:
    """Serve the leading dimensions of another embedder's vectors."""

    def __init__(self, inner: Embedder, dimensions: int) -> None:
        self.name = f"{inner.name}, {dimensions} dimensions"
        self._inner = inner
        self._dimensions = dimensions

    def embed(self, texts: Sequence[str]) -> Vectors:
        return truncate(self._inner.embed(texts), self._dimensions)
