"""The figure of the final chest X-ray comparisons."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from benchmarks.review import final_figures as ff


def _report() -> dict:
    def contrast(name: str, delta: float) -> dict:
        return {
            "name": name, "delta": delta, "lo": delta - 1.0, "hi": delta + 1.0,
            "per_seed": [delta + 0.1 * i for i in range(-2, 3)],
        }  # fmt: skip

    return {
        "primary_rule": "val_sens",
        "rules": {
            "val_sens": {
                "contrasts": [contrast("P1", -0.5), contrast("P2", -0.1), contrast("P3", -0.4)]
            }
        },
    }


def test_rows_are_the_primary_contrasts_in_order() -> None:
    rows = ff.rows(_report())
    assert [r["label"] for r in rows] == list(ff.ROW_LABELS.values())
    assert rows[1]["delta"] == -0.1
    assert len(rows[0]["per_seed"]) == 5


# The figure is typeset by LaTeX (the project's figure style), and CI has no LaTeX installed.
@pytest.mark.skipif(
    shutil.which("latex") is None, reason="drawing the figure needs a LaTeX installation"
)
def test_the_figure_is_written_in_both_themes(tmp_path: Path) -> None:
    source = tmp_path / "report.json"
    source.write_text(json.dumps(_report()))
    paths = ff.main([str(source), str(tmp_path / "out")])
    assert sorted(p.name for p in paths) == [
        "chest-xray-seeds-dark.svg", "chest-xray-seeds.pdf", "chest-xray-seeds.svg",
    ]  # fmt: skip
    assert all(p.stat().st_size > 1000 for p in paths)
