"""The figure of the final chest X-ray comparisons, drawn from the analysis report.

python -m benchmarks.review.final_figures REPORT_JSON OUT_DIR
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from benchmarks.review import figures

NAME = "chest-xray-seeds"
ROW_LABELS = {
    "P1": "vs. the same boost on random positives (6x)",
    "P2": "vs. a tuned class weight",
    "P3": "vs. plain training (CE)",
}


def rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the primary contrasts at the primary rule, in the order of ``ROW_LABELS``."""
    found = {c["name"]: c for c in report["rules"][report["primary_rule"]]["contrasts"]}
    return [
        {"label": label, **{k: found[name][k] for k in ("delta", "lo", "hi", "per_seed")}}
        for name, label in ROW_LABELS.items()
    ]


def draw(data: list[dict[str, Any]], theme: figures.Theme) -> plt.Figure:
    """Every seed's difference, the mean and its 95% interval, with the +/-1 point region."""
    fig, ax = plt.subplots(figsize=(6.0, 2.3))
    ax.axvspan(-1, 1, color=theme.grid, alpha=0.9, lw=0, zorder=0)
    ax.axvline(0, color=theme.muted, lw=0.6, zorder=1)
    colour = theme.roles["aucreshape"]
    for i, row in enumerate(data):
        y = len(data) - 1 - i
        seeds = row["per_seed"]
        jitter = [(k - (len(seeds) - 1) / 2) * 0.025 for k in range(len(seeds))]
        ax.scatter(seeds, [y + 0.18 + j for j in jitter], s=9, color=theme.muted, lw=0, zorder=2)
        ax.plot([row["lo"], row["hi"]], [y, y], color=colour, lw=1.6, zorder=3)
        ax.scatter([row["delta"]], [y], s=26, color=colour, zorder=4)
    ax.set_yticks(range(len(data)), [row["label"] for row in reversed(data)])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-4, 4)
    ax.set_xlabel(r"AUCReshaping minus the other method, sensitivity at 98\% specificity (points)")
    ax.set_title("Chest X-ray, effusion: every seed, mean and 95\\% interval", loc="left")
    fig.tight_layout()
    return fig


def main(argv: Sequence[str] | None = None) -> list[Path]:
    """Draw the figure from a report file into a folder; return the written paths."""
    source, out = (sys.argv[1:] if argv is None else list(argv))[:2]
    data = rows(json.loads(Path(source).read_text()))
    return figures.render(lambda theme: draw(data, theme), NAME, Path(out))


if __name__ == "__main__":
    for path in main():
        print(path)
