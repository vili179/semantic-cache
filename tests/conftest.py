import re
import zlib
from collections.abc import Sequence

import numpy as np
import pytest

from semcache.embedders import Vectors, unit

SIZE = 1 << 14  # Large enough that no two test words collide.


class WordHash:
    """Texts that share words get similar vectors. Counts what it embeds."""

    name = "word hash"

    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed(self, texts: Sequence[str]) -> Vectors:
        self.texts.extend(texts)
        out = np.zeros((len(texts), SIZE), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                out[row, zlib.crc32(word.encode()) % SIZE] += 1
        return unit(out)


@pytest.fixture
def embedder() -> WordHash:
    return WordHash()
