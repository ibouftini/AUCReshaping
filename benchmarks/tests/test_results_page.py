"""Every number in the tables of the docs' Results page matches the published reports."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).parents[2]
PAGE = (ROOT / "docs" / "results.md").read_text()
REPORTS = ROOT / "benchmarks" / "reports"


def _report(name: str) -> dict[str, Any]:
    return json.loads((REPORTS / f"{name}.json").read_text())


def _row(label: str) -> list[str]:
    """Return the cells of the table row that starts with ``label``."""
    rows = [line for line in PAGE.splitlines() if line.startswith(f"| {label} |")]
    assert len(rows) == 1, label
    return [cell.strip() for cell in rows[0].strip("|").split("|")]


def _interval(delta: float, lo: float, hi: float) -> str:
    return f"{delta:+.1f} [{lo:+.1f}, {hi:+.1f}]"


@pytest.mark.parametrize(
    ("label", "name"),
    [
        ("Plain training with class-ratio weights (CE)", "P3"),
        ("A tuned class weight", "P2"),
        ("A random control at about 6x", "P1"),
    ],
)
def test_chest_xray_rows(label: str, name: str) -> None:
    report = _report("chest_xray")
    found = {c["name"]: c for c in report["rules"]["val_sens"]["contrasts"]}[name]
    cells = _row(label)
    assert cells[1:] == [
        f"{found['ours_sens']:.1f}",
        f"{found['theirs_sens']:.1f}",
        _interval(found["delta"], found["lo"], found["hi"]),
    ]


def test_chest_xray_case_and_range() -> None:
    report = _report("chest_xray")
    assert report["conclusion"]["case"] == "C"
    means = [
        sum(r["sens_roc"] for r in rows) / len(rows)
        for rows in report["rules"]["val_sens"]["arms"].values()
    ]
    assert f"between\n{min(means):.1f}% and {max(means):.1f}%" in PAGE or (
        f"between {min(means):.1f}% and {max(means):.1f}%" in PAGE.replace("\n", " ")
    )
    assert f"AUC of {report['conclusion']['ce_auc']:.3f}" in PAGE


@pytest.mark.parametrize("spec", ["0.98", "0.99", "0.9999"])
def test_credit_card_rows(spec: str) -> None:
    report = _report("credit_card")
    metric = f"sens_normal@{spec}"
    ce = 100 * report["arms"]["ce"][metric]["mean"]
    ours = 100 * report["arms"]["ar_band_normal"][metric]["mean"]
    diff = report["contrasts"]["ar_band_normal - ce"][metric]
    label = f"{float(spec) * 100:g}%"
    assert _row(label)[1:] == [
        f"{ce:.1f}",
        f"{ours:.1f}",
        _interval(diff["mean"], diff["low"], diff["high"]),
    ]


def _counts(regime: str, arm: str, minus: str) -> list[str]:
    report = _report("simulations")
    claims = [
        c["claim"]
        for row in report["rows"]
        if row["regime"] == regime and row["epochs"] == 20
        for c in row["contrasts"]
        if c["arm"] == arm and c["minus"] == minus
    ]
    assert len(claims) == 14
    kinds = Counter(
        "above" if c.startswith("gain") else "below" if c.startswith("loss")
        else "within" if c.startswith("no difference") else "inconclusive"
        for c in claims
    )  # fmt: skip
    return [str(kinds["above"]), str(kinds["within"]), str(kinds["below"])]


@pytest.mark.parametrize(
    ("label", "regime", "arm", "minus"),
    [
        ("Rare class boosted | Plain training", "rare", "aucreshape", "ce"),
        ("Rare class boosted | A tuned class weight", "rare", "aucreshape", "weighted_bce"),
        ("Rare class boosted | A random control", "rare", "aucreshape", "matched_random"),
        ("Common class boosted | Plain training", "paper", "aucreshape", "ce"),
        ("Common class boosted | A tuned class weight", "paper", "aucreshape", "weighted_bce"),
        ("Common class boosted | A random control", "paper", "aucreshape", "matched_random"),
        ("Common class boosted, about 6x | Plain training", "paper", "aucreshape_6x", "ce"),
    ],
)
def test_simulation_counts(label: str, regime: str, arm: str, minus: str) -> None:
    assert _row(label)[2:] == _counts(regime, arm, minus)


@pytest.mark.parametrize(
    ("tag", "regime", "epochs", "minus"),
    [
        ("linear_2000", "rare", 20, "weighted_bce"),
        ("linear_2000", "paper", 20, "weighted_bce"),
        ("linear_2000", "paper", 60, "weighted_bce"),
        ("linear_2000", "rare", 60, "weighted_bce"),
        ("mlp_256_256_2000", "rare", 20, "weighted_bce"),
    ],
)
def test_simulation_intervals_quoted_in_the_text(
    tag: str, regime: str, epochs: int, minus: str
) -> None:
    row = next(
        r
        for r in _report("simulations")["rows"]
        if (r["name"], r["tag"], r["regime"], r["epochs"]) == ("S-6", tag, regime, epochs)
    )
    c = next(c for c in row["contrasts"] if c["arm"] == "aucreshape" and c["minus"] == minus)
    text = PAGE.replace("\n", " ")
    quoted = _interval(c["delta"], c["lo"], c["hi"])
    # In prose a loss reads "by 3.1 points [-4.0, -2.2]".
    spoken = f"{abs(c['delta']):.1f} points [{c['lo']:+.1f}, {c['hi']:+.1f}]"
    assert quoted in text or spoken in text
