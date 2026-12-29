"""Chat with the cache in front of a model: python -m evaluation.demo [--live]

Without --live, the model is a stand-in, so no key is needed. With it, answers
come from Gemini. Both use the local embedding model and the frozen threshold.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from evaluation.data import build_task
from evaluation.experiment import fit_verifier
from evaluation.run import DEVELOPMENT_SEED, RESULTS, VERIFIED, VERIFIED_KEY, development_turns
from semcache.cache import SemanticCache
from semcache.chat import Assistant, GeminiChat, Model
from semcache.embedders import MiniLM, StoredEmbedder
from semcache.keys import Turn
from semcache.verifier import WordWeights

SCRIPT = (
    ("ana", "What is the impact of climate change on corn yields in the US?"),
    ("ana", "What about wheat?"),
    ("ben", "How do interest rates affect the price of gold?"),
    ("ben", "What about wheat?"),
    ("cam", "What is the impact of climate change on wheat yields in the US?"),
    ("dee", "How does global warming affect the productivity of maize crops?"),
)


class StandIn:
    def answer(self, history: Sequence[Turn], question: str) -> str:
        return f"(model answer to: {' > '.join([*(t.question for t in history), question])})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    live = parser.parse_args().live

    data = Path("data")
    frozen = json.loads((RESULTS / "minilm-frozen.json").read_text())
    embedder = StoredEmbedder(MiniLM(data / "minilm"), data / "embeddings.sqlite", batch_size=4096)
    turns = development_turns(data)
    task = build_task(turns, frozen["size"]["conversations"], DEVELOPMENT_SEED)
    verifier = fit_verifier(task, VERIFIED_KEY, embedder, WordWeights.fit(t.rewrite for t in turns))
    threshold = frozen["runs"][0]["methods"][VERIFIED]["threshold"]
    model: Model = GeminiChat() if live else StandIn()
    chat = Assistant(model, SemanticCache(embedder, VERIFIED_KEY, threshold, verifier))
    for session, question in SCRIPT:
        reply = chat.ask(session, question)
        print(f"{session}: {question}\n  [{'cache' if reply.from_cache else 'model'}] {reply.text}")


if __name__ == "__main__":
    main()
