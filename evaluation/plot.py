"""Draw the README figure from the saved results: python -m evaluation.plot"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation.run import RESULTS, VERIFIED

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> None:
    tested = json.loads((RESULTS / "minilm-test.json").read_text())[0]["qrecc_test"]
    # Drawn in this order, which also fixes the colors.
    series = {
        VERIFIED: ("Retrieve, then verify", "#257de0"),
        "rare-word overlap": ("Rare words only, no embedding", "#f47230"),
        "joined, 20 turns": ("Embed the whole conversation", "#00b894"),
    }
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    figure, axis = plt.subplots(figsize=(8.6, 4.8), dpi=200)
    for name, (label, color) in series.items():
        points = [(100 * x, 100 * y) for x, y in tested["curves"][name] if x <= 0.2]
        axis.plot(*zip(*points, strict=True), color=color, linewidth=2)
        axis.annotate(
            label,
            points[-1],
            (8, 6 if "Rare" in label else -4),
            textcoords="offset points",
            color=INK,
            va="center",
        )
    chosen = tested["methods"][VERIFIED]
    x, y = 100 * chosen["false_hits"], 100 * chosen["correct_hits"]
    axis.plot(x, y, "o", color=series[VERIFIED][1], markersize=9, markeredgecolor="white", zorder=5)
    axis.annotate(
        f"In use: {y:.0f}% of repeats,\n{x:.0f}% false hits",
        (x, y),
        (-4, 44),
        textcoords="offset points",
        color=INK,
        arrowprops={"arrowstyle": "-", "color": MUTED, "shrinkB": 6, "relpos": (0.03, 0)},
    )
    axis.set(xlim=(0, 20), ylim=(0, 100), xticks=range(0, 21, 5))
    axis.set_xlabel("New questions that got a wrong cached answer (%)", color=MUTED)
    axis.set_ylabel("Repeated questions answered from cache (%)", color=MUTED)
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, length=0)
    axis.spines[:].set_visible(False)
    figure.suptitle(
        "At 2% wrong answers, words plus embeddings answer the most repeats",
        x=0.02,
        ha="left",
        color=INK,
        fontsize=13.5,
        fontweight="bold",
    )
    size = tested["size"]["conversations"]
    figure.text(0.02, 0.895, f"QReCC test, {size:,} conversations, all-MiniLM-L6-v2", color=MUTED)
    figure.subplots_adjust(left=0.09, right=0.72, top=0.85, bottom=0.13)
    Path("docs").mkdir(exist_ok=True)
    figure.savefig("docs/tradeoff.png")


if __name__ == "__main__":
    main()
