"""The synthetic confirmation: frozen settings, fresh seeds, predictions fixed in advance (S13e)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benchmarks.review import analysis, reanalysis, stats
from benchmarks.review import finetune_lab as lab
from benchmarks.review import synthetic_confirm as sc

LAB_RESULTS = Path(__file__).parents[1] / "results" / "s13c" / "lab-extended"
FAST = sc.Settings(seeds=(1990, 1991), n_boot=20, scale=0.02, pretrain_epochs=4)
LEAD = ("S-6", "linear_2000")


def _job(name: str, tag: str, regime: str, epochs: int = 2) -> sc.Job:
    found = next(j for j in sc.plan() if (j.name, j.tag, j.regime) == (name, tag, regime))
    return sc.Job(found.name, found.level, found.regime, epochs)


def test_the_plan_is_every_level_in_both_regimes_plus_the_speed_check() -> None:
    plan = sc.plan()
    assert len(plan) == 30
    assert len({job.key for job in plan}) == 30
    assert sum(job.epochs == 20 for job in plan) == 28
    long = [job for job in plan if job.epochs == 60]
    assert {(j.name, j.tag) for j in long} == {LEAD}
    assert {j.regime for j in long} == {"rare", "paper"}
    assert {job.name for job in plan} == {"S-6", "S-7", "S-8"}


def test_shards_partition_the_plan_and_split_the_longest_jobs() -> None:
    parts = [sc.plan()[i::2] for i in range(2)]
    assert sum(len(part) for part in parts) == 30
    assert [sum(j.tag == "mlp_256_256_20000" for j in part) for part in parts] == [1, 1]


def test_seeds_are_fresh() -> None:
    old = lab.Settings()
    seeds = sc.Settings().seeds
    assert seeds == tuple(range(2000, 2020))
    assert set(seeds).isdisjoint({*old.seeds, *old.tune_seeds, *sc.SMOKE_SEEDS})


def test_frozen_settings_are_the_ones_the_lab_chose() -> None:
    if not LAB_RESULTS.exists():
        pytest.skip("the lab's results are local and not in git")
    rows = [
        json.loads(line)
        for path in LAB_RESULTS.rglob("levels.jsonl")
        for line in path.read_text().splitlines()
    ]
    chosen = {
        (r["name"], r["tag"], r["regime"]): (
            r["chosen"]["aucreshape"]["combine"],
            r["chosen"]["aucreshape"]["min_ratio"],
            r["chosen"]["weighted_bce"]["factor"],
        )
        for r in rows
        if r["name"] in ("S-6", "S-7", "S-8")
    }
    assert chosen == sc.FROZEN


def test_the_paper_regime_adds_the_stronger_setting_and_its_control() -> None:
    rare, paper = sc.arms(_job(*LEAD, "rare")), sc.arms(_job(*LEAD, "paper"))
    assert list(rare) == ["ce", "aucreshape", "weighted_bce", "matched_random", "matched_above"]
    assert list(paper) == [*rare, "aucreshape_6x", "matched_random_6x"]
    assert paper["aucreshape_6x"] == ("aucreshape", {"combine": "band", "min_ratio": 0.1})
    assert paper["matched_random_6x"] == ("matched_random", {"combine": "band", "min_ratio": 0.1})
    assert rare["matched_random"][1] == rare["aucreshape"][1]


def test_contrasts_only_name_arms_that_run() -> None:
    for regime in ("rare", "paper"):
        job = _job(*LEAD, regime)
        assert {arm for pair in sc.contrast_pairs(job) for arm in pair} <= set(sc.arms(job))
    assert ("aucreshape_6x", "matched_random_6x") in sc.contrast_pairs(_job(*LEAD, "paper"))


@pytest.mark.parametrize("arm", ["ce", "aucreshape", "weighted_bce", "matched_random"])
def test_fine_tuning_is_the_labs(arm: str) -> None:
    job = _job("S-6", "mlp_32_2000", "paper", epochs=3)
    old = lab.Settings(finetune_epochs=3, scale=0.2, pretrain_epochs=4)
    v, spec, state, _ = lab._prepare(job.name, job.level, job.regime, 1990, old)
    kind, params = sc.arms(job)[arm]
    expected = lab.finetune(v, spec, state, kind, params, 1990, old)
    out = sc.finetune(v, spec, state, kind, params, 1990, epochs=3)
    assert out["epoch"] == expected["epoch"]
    assert out["val_sens"] == expected["val_sens"]
    assert out["test"].equal(expected["test"])
    assert out["boosted_fraction"] == expected["boosted_fraction"]
    assert out["recipient_overlap"] == expected["recipient_overlap"]
    # The validation scores belong to the same epoch as the test scores.
    again = analysis.sens_at_spec(out["val"].numpy(), v.y_val.numpy(), 0.98)
    assert again == out["val_sens"]


def test_the_joint_bootstrap_equals_the_pairwise_one() -> None:
    rng = np.random.default_rng(0)
    labels = [(rng.random(400) < 0.3).astype(np.float32) for _ in range(4)]
    scores = {
        arm: [(rng.normal(size=400) + (1 + shift) * y).astype(np.float32) for y in labels]
        for arm, shift in (("a", 0.0), ("b", 0.4), ("c", -0.2))
    }
    pairs = [("b", "a"), ("c", "a"), ("b", "c")]
    joint = sc.joint_bootstrap(labels, scores, pairs, n_boot=50)
    for arm, minus in pairs:
        groups = [
            stats.PairedGroup(y, a[None], b[None])
            for y, a, b in zip(labels, scores[minus], scores[arm], strict=True)
        ]
        single = stats.two_level_bootstrap(
            groups, lambda s, y: analysis.sens_at_spec(s, y, 0.98), n_boot=50
        )
        assert joint[arm, minus] == single


def test_a_job_reports_both_readouts_and_the_wider_interval() -> None:
    row = sc.run_job(_job("S-7", "200_0.1", "paper"), FAST)
    json.dumps(row)
    assert row["status"] == "ok"
    assert row["seeds"] == [1990, 1991]
    assert set(row["arms"]) == set(sc.arms(_job("S-7", "200_0.1", "paper")))
    for arm in row["arms"].values():
        for field in ("sens", "sens_val_threshold", "realised_specificity", "epoch"):
            assert len(arm[field]) == 2
        assert all(0 <= value <= 100 for value in arm["realised_specificity"])
    for c in row["contrasts"]:
        one, two = row["arms"][c["arm"]]["sens"], row["arms"][c["minus"]]["sens"]
        assert c["per_seed"] == pytest.approx([a - b for a, b in zip(one, two, strict=True)])
        assert c["delta"] == pytest.approx(np.mean(c["per_seed"]))
        assert c["lo"] == min(c["bootstrap"][0], c["t"][0])
        assert c["hi"] == max(c["bootstrap"][1], c["t"][1])
        assert c["claim"] == reanalysis.claim_label(c["lo"], c["hi"])
        assert 0 <= c["p"] <= 1
    assert set(row["strength"]) == {"aucreshape", "aucreshape_6x"}


def test_the_validation_threshold_readout_is_sensitivity_then_specificity() -> None:
    job = _job("S-7", "200_0.1", "rare")
    row = sc.run_job(job, FAST)
    old = lab.Settings(pretrain_epochs=FAST.pretrain_epochs, scale=FAST.scale)
    v, spec, state, _ = lab._prepare(job.name, job.level, job.regime, 1990, old)
    out = sc.finetune(v, spec, state, "ce", {}, 1990, job.epochs)
    cut = reanalysis.threshold_cut(out["val"].numpy(), v.y_val.numpy(), 0.98)
    above, y = out["test"].numpy() > cut, v.y_test.numpy() > 0.5
    ce = row["arms"]["ce"]
    assert ce["sens_val_threshold"][0] == pytest.approx(100 * above[y].mean())
    assert ce["realised_specificity"][0] == pytest.approx(100 * (~above[~y]).mean())


@pytest.mark.parametrize("boot_p", [1e-6, 1.0])
def test_the_larger_p_value_is_reported(boot_p: float) -> None:
    fields = ("sens", "sens_val_threshold")
    read = {
        "a": {field: [31.0, 32.5, 33.0] for field in fields},
        "b": {field: [30.0, 30.0, 30.0] for field in fields},
    }
    estimate = stats.Estimate(0.02, 0.01, 0.03, boot_p, 3, 3)
    t_p = stats.paired_t_p_value([1.0, 2.5, 3.0])
    assert 1e-6 < t_p < 1.0
    assert sc._contrast(read, "a", "b", estimate)["p"] == max(boot_p, t_p)


def test_a_failed_job_is_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: Any) -> None:
        raise RuntimeError("no luck")

    monkeypatch.setattr(sc, "run_job", broken)
    job = _job(*LEAD, "rare")
    row = sc.safe_job(job, FAST)
    assert row["key"] == job.key
    assert "no luck" in row["status"]


def _contrast(arm: str, minus: str, lo: float, hi: float, p: float = 0.001) -> dict[str, Any]:
    claim = reanalysis.claim_label(lo, hi)
    delta = (lo + hi) / 2
    half = {"delta": delta, "t": [lo, hi]}
    return {
        "arm": arm, "minus": minus, "delta": delta, "lo": lo, "hi": hi, "p": p,
        "claim": claim, "val_threshold": half,
    }  # fmt: skip


def _study(**changes: tuple[float, float]) -> list[dict[str, Any]]:
    """Every job with all contrasts in +/-0.5, except the lead's gains and the known loss."""
    rows = []
    for job in sc.plan():
        contrasts = []
        for arm, minus in sc.contrast_pairs(job):
            lo, hi = -0.5, 0.5
            if (job.name, job.tag) == LEAD and arm == "aucreshape" and minus != "matched_above":
                lo, hi = 1.2, 2.5
            if (job.tag, job.regime, minus) == ("mlp_256_256_2000", "rare", "weighted_bce"):
                lo, hi = -3.0, -0.8
            lo, hi = changes.get(f"{job.key}|{arm}|{minus}", (lo, hi))
            contrasts.append(_contrast(arm, minus, lo, hi))
        rows.append(
            {
                "key": job.key, "name": job.name, "tag": job.tag, "regime": job.regime,
                "epochs": job.epochs, "status": "ok", "code": "c", "seeds": [2000, 2001],
                "contrasts": contrasts, "strength": {},
                "arms": {
                    a: {"sens": [30.0, 31.0], "sens_val_threshold": [29.0, 30.0],
                        "realised_specificity": [98.0, 97.0], "epoch": [3, 4]}
                    for a in sc.arms(job)
                },
            }
        )  # fmt: skip
    return rows


def _lab_rows(lo: float, hi: float) -> list[dict[str, Any]]:
    minus = ("ce", "weighted_bce", "matched_random", "same_boost_random", "matched_above")
    return [
        {"name": j.name, "tag": j.tag, "regime": j.regime,
         "contrasts": [{"minus": m, "delta": (lo + hi) / 2, "lo": lo, "hi": hi} for m in minus]}
        for j in sc.plan() if j.epochs == 20
    ]  # fmt: skip


def test_predictions_hold_when_the_lab_repeats() -> None:
    report = sc.analyse(_study(), _lab_rows(0.2, 0.9))
    assert report["missing"] == report["failed"] == report["duplicates"] == []
    assert len(report["lead"]) == 6
    assert all(c["confirmed"] for c in report["lead"])
    assert report["lead"][0]["p_holm"] == pytest.approx(0.006)
    assert report["loss"]["confirmed"]
    assert len(report["elsewhere"]) == 25
    assert {c["result"] for c in report["elsewhere"]} == {"within 1 point"}
    assert {c["arm"] for c in report["elsewhere"] if c["regime"] == "paper"} == {"aucreshape_6x"}
    assert len(report["speed_check"]) == 2
    assert all(c["gain_remains"] for c in report["speed_check"])


def test_predictions_fail_when_they_should() -> None:
    lead, long = "S-6|linear_2000|rare|20", "S-6|linear_2000|rare|60"
    other = "S-7|200_0.02|rare|20"
    report = sc.analyse(
        _study(
            **{
                f"{lead}|aucreshape|weighted_bce": (-0.2, 1.4),
                f"{long}|aucreshape|weighted_bce": (-0.6, 0.4),
                f"{other}|aucreshape|matched_random": (1.1, 2.0),
                "S-8|0.1|rare|20|aucreshape|matched_random": (-0.4, 1.3),
            }
        ),
        _lab_rows(0.2, 0.9),
    )
    assert [c["confirmed"] for c in report["lead"]].count(False) == 1
    assert [c["gain_remains"] for c in report["speed_check"]].count(False) == 1
    results = {(c["key"]): c["result"] for c in report["elsewhere"]}
    assert results[other] == "outside 1 point"
    assert results["S-8|0.1|rare|20"] == "inconclusive"


def test_the_labs_conclusions_are_compared_one_by_one() -> None:
    key = "S-7|200_0.02|rare|20|aucreshape|ce"
    for new, expected in (
        ((0.1, 0.5), "confirmed"),
        ((-0.1, 0.5), "not confirmed"),
        ((-0.5, -0.1), "reversed"),
    ):
        report = sc.analyse(_study(**{key: new}), _lab_rows(0.2, 0.9))
        found = [c for c in report["against_lab"] if f"{c['key']}|aucreshape|{c['minus']}" == key]
        assert [c["result"] for c in found] == [expected]
    # An inconclusive lab result holds no conclusion to confirm or reverse.
    assert sc.analyse(_study(), _lab_rows(-0.2, 0.9))["against_lab"] == []


def test_incomplete_studies_are_visible_and_mixed_code_is_refused() -> None:
    rows = _study()
    rows[3]["status"] = "failed: RuntimeError()"
    report = sc.analyse([*rows[:-1], rows[0]], _lab_rows(0.2, 0.9))
    assert report["missing"] == [rows[-1]["key"]]
    assert report["failed"] == [rows[3]["key"]]
    assert report["duplicates"] == [rows[0]["key"]]
    rows[1]["code"] = "other"
    with pytest.raises(ValueError, match="code"):
        sc.analyse(rows, _lab_rows(0.2, 0.9))


def test_markdown_names_every_level_and_is_ascii() -> None:
    text = sc.markdown(sc.analyse(_study(), _lab_rows(0.2, 0.9)))
    assert text.isascii()
    for job in sc.plan():
        assert job.tag in text


def test_kernels_are_private_offline_and_use_their_own_bundle(tmp_path: Path) -> None:
    folder = sc.make_kernel(tmp_path, "someone", 1, 2)
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True
    assert meta["enable_internet"] is meta["enable_gpu"] is False
    assert meta["dataset_sources"] == ["someone/aucreshape-s13e-synth-code"]
    source = (folder / "kernel.py").read_text()
    compile(source, "kernel.py", "exec")
    assert '"--index", "1", "--shards", "2"' in source
    smoke = sc.make_kernel(tmp_path, "someone", 0, 1, smoke=True)
    assert smoke.name.endswith("smoke")
    assert "--smoke" in (smoke / "kernel.py").read_text()


def test_the_smoke_run_covers_the_plan_on_other_seeds() -> None:
    settings = sc.smoke_settings()
    assert settings.seeds == sc.SMOKE_SEEDS
    assert settings.scale == 1.0
    assert math.isclose(settings.n_boot, 20)
