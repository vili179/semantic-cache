"""Write what the service loads: python -m evaluation.build_service"""

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np

from evaluation.data import build_task
from evaluation.experiment import fit_verifier
from evaluation.retrieval import load_quac
from evaluation.run import DEVELOPMENT_SEED, RESULTS, VERIFIED, VERIFIED_KEY, development_turns
from semcache.embedders import MiniLM, StoredEmbedder
from semcache.retrieval import PassageIndex
from semcache.verifier import WordWeights


def main() -> None:
    data, folder = Path("data"), Path("artifacts")
    folder.mkdir(exist_ok=True)
    embedder = StoredEmbedder(MiniLM(data / "minilm"), data / "embeddings.sqlite", batch_size=4096)
    frozen = json.loads((RESULTS / "minilm-frozen.json").read_text())
    turns = development_turns(data)
    task = build_task(turns, frozen["size"]["conversations"], DEVELOPMENT_SEED)
    weights = WordWeights.fit(t.rewrite for t in turns)
    joblib.dump(
        {
            "verifier": fit_verifier(task, VERIFIED_KEY, embedder, weights),
            "threshold": frozen["runs"][0]["methods"][VERIFIED]["threshold"],
            "turns": VERIFIED_KEY.turns,
            "history_weight": VERIFIED_KEY.history_weight,
        },
        folder / "verifier.joblib",
    )
    passages, _ = load_quac(data)
    np.save(folder / "passages.npy", PassageIndex(passages, embedder).vectors)
    (folder / "passages.json").write_text(json.dumps([asdict(p) for p in passages]))
    shutil.copytree(data / "minilm", folder / "minilm", dirs_exist_ok=True)


if __name__ == "__main__":
    main()
