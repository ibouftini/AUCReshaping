"""Secondary study 1: fine-tuning the credit-card baseline with AUCReshaping (S13e)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from aucreshape import AUCReshapingLoss
from benchmarks.review import cc_finetune as ft
from benchmarks.review import cc_reconcile as cc
from benchmarks.review.xray import MatchedBoost


def _data(n: int = 1500, frauds: int = 60, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Small separable-ish data: frauds sit lower on the first feature."""
    rng = np.random.default_rng(seed)
    fraud = np.zeros(n, dtype=bool)
    fraud[rng.choice(n, frauds, replace=False)] = True
    features = rng.normal(size=(n, 4)).astype(np.float32)
    features[fraud, 0] -= 1.5
    return features, fraud


SMALL = {
    "base_epochs": 2,
    "finetune_epochs": 3,
    "checkpoints": (1, 3),
    "n_test": 300,
    "n_test_fraud": 15,
}


# ---------------------------------------------------------------------------------- the design


def test_design_is_the_written_one() -> None:
    assert tuple(range(2000, 2010)) == ft.SPLITS
    assert ft.FINETUNE_EPOCHS == 20
    assert ft.CHECKPOINTS == (5, 10, 20)
    assert ft.SPECIFICITIES == (0.90, 0.92, 0.95, 0.98, 0.99)
    assert ft.BOOST == 0.2
    assert ft.ARMS == (
        "ce",
        "ar_band_normal",
        "ar_sum_normal",
        "ar_band_fraud",
        "ar_sum_fraud",
        "matched_band_normal",
        "matched_band_fraud",
    )
    assert ft.CONTROLS == {
        "ar_band_normal": "matched_band_normal",
        "ar_band_fraud": "matched_band_fraud",
    }


def test_start_is_the_baseline_that_reproduced_the_paper() -> None:
    base = ft.BASE
    assert base.momentum == 0.0
    assert base.lr == 0.01
    assert base.batch_size == 100
    assert base.pos_weight == 5.0
    assert base.weighted_class == "normal"
    assert base.epochs == 200
    assert base.widths == (64, 32)
    assert base.dropout == 0.5


def test_seeds_are_fresh() -> None:
    assert not set(ft.SPLITS) & {cc.BASE_SPLIT, *cc.REPEAT_SPLITS}
    assert ft.finetune_seed(2003) == 2004


def test_shards_partition_the_splits() -> None:
    parts = [ft.shard(ft.SPLITS, i, 3) for i in range(3)]
    assert sorted(s for part in parts for s in part) == list(ft.SPLITS)


# ------------------------------------------------------------------------------- the two views


def test_view_keeps_normal_or_flips_to_fraud() -> None:
    z = torch.tensor([2.0, -1.0, 0.5])
    normal = torch.tensor([1.0, 0.0, 1.0])
    logits, targets = ft.view(z, normal, "normal")
    assert torch.equal(logits, z)
    assert torch.equal(targets, normal)
    logits, targets = ft.view(z, normal, "fraud")
    assert torch.equal(logits, -z)
    assert torch.equal(targets, 1.0 - normal)


@pytest.mark.parametrize("boosted", ["normal", "fraud"])
def test_unboosted_loss_equals_the_baseline_loss_in_both_views(boosted: str) -> None:
    torch.manual_seed(0)
    z = torch.randn(64, requires_grad=True)
    normal = (torch.rand(64) > 0.2).float()
    expected = cc.weighted_bce(z, normal, 5.0, "normal")
    pos_weight, scale = ft.class_weights(boosted)
    logits, targets = ft.view(z, normal, boosted)
    got = scale * torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=torch.tensor(pos_weight)
    )
    assert float(got.detach()) == pytest.approx(float(expected.detach()), rel=1e-6)
    (g1,) = torch.autograd.grad(expected, z)
    (g2,) = torch.autograd.grad(got, z)
    assert torch.allclose(g1, g2, atol=1e-7)


def test_min_negatives_is_one_epoch_capped_at_the_default() -> None:
    assert ft.min_negatives(391) == 391
    assert ft.min_negatives(227_454) == 1000


# ---------------------------------------------------------------------------------- arm losses


def _start(n: int = 400, frauds: int = 40) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(1)
    normal = torch.ones(n)
    normal[:frauds] = 0.0
    z = torch.randn(n) + 2.0 * normal
    return z, normal


def test_ce_arm_is_the_baseline_loss() -> None:
    z, normal = _start()
    arm = ft.arm_loss("ce", z, normal, seed=0)
    assert arm.boosted == "normal"
    assert arm.scale == 1.0
    assert arm.tracker is None
    expected = cc.weighted_bce(z, normal, 5.0, "normal")
    logits, targets = ft.view(z, normal, arm.boosted)
    assert float(arm.scale * arm.loss(logits, targets)) == pytest.approx(float(expected))


@pytest.mark.parametrize(
    ("name", "combine", "boosted"),
    [
        ("ar_band_normal", "band", "normal"),
        ("ar_sum_normal", "sum", "normal"),
        ("ar_band_fraud", "band", "fraud"),
        ("ar_sum_fraud", "sum", "fraud"),
    ],
)
def test_aucreshape_arms_follow_the_design(name: str, combine: str, boosted: str) -> None:
    z, normal = _start()
    arm = ft.arm_loss(name, z, normal, seed=0)
    assert isinstance(arm.loss, AUCReshapingLoss)
    assert arm.boosted == boosted
    assert arm.loss.combine == combine
    assert arm.loss.mode == "prob"
    assert arm.loss.min_ratio == pytest.approx(0.1)
    assert arm.tracker is arm.loss.tracker
    assert arm.scale == (1.0 if boosted == "normal" else 5.0)
    # seeded from the start model's scores: ready before any training step
    assert bool(arm.tracker.ready.all())
    assert torch.isfinite(arm.tracker.active_thresholds()).all()


@pytest.mark.parametrize("boosted", ["normal", "fraud"])
def test_seeded_thresholds_are_the_start_models_operating_points(boosted: str) -> None:
    from aucreshape import metrics

    z, normal = _start()
    arm = ft.arm_loss(f"ar_band_{boosted}", z, normal, seed=0)
    logits, targets = ft.view(z, normal, boosted)
    expected = metrics.threshold_at_specificity(logits, targets, list(ft.SPECIFICITIES))
    got = arm.tracker.active_thresholds().reshape(-1)
    assert torch.allclose(got, expected.reshape(-1).float())


@pytest.mark.parametrize("boosted", ["normal", "fraud"])
def test_control_matches_its_aucreshape_arm(boosted: str) -> None:
    z, normal = _start()
    arm = ft.arm_loss(f"matched_band_{boosted}", z, normal, seed=3)
    assert isinstance(arm.loss, MatchedBoost)
    assert arm.loss.rule == "random"
    assert arm.loss.base.combine == "band"
    assert arm.boosted == boosted
    assert arm.tracker is arm.loss.tracker
    assert bool(arm.tracker.ready.all())


def test_epoch_tracker_takes_over_after_one_epoch_of_frauds() -> None:
    from aucreshape import ThresholdTracker

    z, normal = _start(n=400, frauds=40)
    arm = ft.arm_loss("ar_band_normal", z, normal, seed=0)
    before = arm.tracker.thresholds.clone()
    logits, targets = ft.view(z - 3.0, normal, "normal")  # every score has moved
    reference = ThresholdTracker(list(ft.SPECIFICITIES), strategy="epoch", min_negatives=40)
    arm.loss.train()
    for i in range(0, 400, 100):
        batch = logits[i : i + 100].clone().requires_grad_(True)
        arm.loss(batch, targets[i : i + 100]).backward()
        reference.update(logits[i : i + 100], targets[i : i + 100])
    arm.tracker.end_epoch()
    reference.end_epoch()
    after = arm.tracker.thresholds
    assert torch.allclose(after, reference.thresholds)  # the epoch's own estimate took over
    assert bool((after < before - 2.0).all())


def test_unknown_arm_is_refused() -> None:
    z, normal = _start()
    with pytest.raises(ValueError, match="Unknown arm"):
        ft.arm_loss("focal", z, normal, seed=0)


# ------------------------------------------------------------------------------------ training


def test_split_runs_every_arm_from_one_start(tmp_path: Path) -> None:
    features, fraud = _data()
    rows = ft.run_split(features, fraud, 2000, tmp_path, **SMALL)
    keys = [row["key"] for row in rows]
    assert keys == ["start_2000", *(f"{arm}_2000" for arm in ft.ARMS)]
    for row in rows:
        assert row["status"] == "ok", row
        assert row["split_seed"] == 2000
    with np.load(tmp_path / "start_2000.npz") as saved:
        assert saved["y_normal"].dtype == bool
        assert saved["y_normal"].sum() == 300 - 15
        start = saved["test_2"]
    for arm in ft.ARMS:
        with np.load(tmp_path / f"{arm}_2000.npz") as saved:
            assert set(saved.files) == {"y_normal", "test_0", "test_1", "test_3"}
            assert np.array_equal(saved["test_0"], start)  # every arm starts from the same model
            assert np.isfinite(saved["test_3"]).all()


def test_arms_share_batches_so_only_the_loss_differs(tmp_path: Path) -> None:
    features, fraud = _data()
    a = ft.run_split(features, fraud, 2000, tmp_path / "a", arms=("ce",), **SMALL)
    b = ft.run_split(features, fraud, 2000, tmp_path / "b", arms=("ce",), **SMALL)
    assert a[1]["train_loss"] == b[1]["train_loss"]
    with np.load(tmp_path / "a" / "ce_2000.npz") as x, np.load(tmp_path / "b" / "ce_2000.npz") as y:
        assert np.array_equal(x["test_3"], y["test_3"])


def test_boost_arms_log_their_strength_and_share(tmp_path: Path) -> None:
    features, fraud = _data()
    rows = {r["arm"]: r for r in ft.run_split(features, fraud, 2000, tmp_path, **SMALL)[1:]}
    assert rows["ce"]["strength"] == [0.0] * 3
    for arm in ("ar_band_normal", "ar_sum_fraud", "matched_band_normal", "matched_band_fraud"):
        assert len(rows[arm]["strength"]) == 3
        assert len(rows[arm]["boosted_share"]) == 3
        assert all(s >= 0.0 for s in rows[arm]["strength"])
        assert all(0.0 <= s <= 1.0 for s in rows[arm]["boosted_share"])
    assert sum(rows["ar_band_normal"]["strength"]) > 0.0
    # sum adds the boosts of all thresholds a sample is below, so it is at least as strong
    assert sum(rows["ar_sum_fraud"]["strength"]) >= sum(rows["ar_band_fraud"]["strength"])


def test_a_failing_arm_is_recorded_and_the_others_still_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    features, fraud = _data()
    real = ft.arm_loss

    def broken(name: str, *args: object, **kwargs: object) -> ft.Arm:
        if name == "ar_sum_normal":
            raise RuntimeError("boom")
        return real(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ft, "arm_loss", broken)
    rows = {r["key"]: r for r in ft.run_split(features, fraud, 2000, tmp_path, **SMALL)}
    assert rows["ar_sum_normal_2000"]["status"] == "error"
    assert "boom" in rows["ar_sum_normal_2000"]["error"]
    assert rows["ar_band_fraud_2000"]["status"] == "ok"


def test_a_diverging_arm_is_recorded_as_nonfinite(tmp_path: Path) -> None:
    features, fraud = _data()
    rows = ft.run_split(
        features, fraud, 2000, tmp_path, arms=("ce",), lr=1e30, **SMALL
    )  # the start already diverges; the arm must not raise
    assert {row["status"] for row in rows} <= {"ok", "nonfinite"}
    assert "nonfinite" in {row["status"] for row in rows}


# --------------------------------------------------------------------------------- the kernels


def test_kernel_is_private_cpu_offline_and_uses_its_own_bundle(tmp_path: Path) -> None:
    folder = ft.make_kernel(tmp_path, "someone", 1, 3)
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    assert meta["id"] == "someone/aucreshape-s13e-cc-1"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is False
    assert meta["enable_internet"] is False
    assert meta["dataset_sources"] == ["mlg-ulb/creditcardfraud", "someone/aucreshape-s13e-code"]
    assert "aucreshape-s13c-code" not in json.dumps(meta)  # the confirmatory kernels pin that one
    code = (folder / "kernel.py").read_text()
    assert "benchmarks.review.cc_finetune" in code
    assert '"--shard", "1"' in code
    assert '"--shards", "3"' in code
    compile(code, "kernel.py", "exec")


def test_smoke_kernel_runs_one_short_split(tmp_path: Path) -> None:
    folder = ft.make_kernel(tmp_path, "someone", 0, 1, smoke=True)
    assert folder.name == "aucreshape-s13e-cc-smoke"
    code = (folder / "kernel.py").read_text()
    assert '"--smoke"' in code


def test_smoke_plan_is_short() -> None:
    plan = ft.worker_plan(0, 1, smoke=True)
    assert plan["splits"] == [2000]
    assert plan["base_epochs"] == 2
    assert plan["finetune_epochs"] == 2
    full = ft.worker_plan(1, 3, smoke=False)
    assert full["splits"] == list(ft.shard(ft.SPLITS, 1, 3))
    assert full["base_epochs"] == 200
    assert full["finetune_epochs"] == 20
    assert full["checkpoints"] == [5, 10, 20]


def test_bundle_has_its_own_name(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    out = ft.make_code_bundle(root, tmp_path / "bundle", "someone")
    meta = json.loads((out / "dataset-metadata.json").read_text())
    assert meta["id"] == "someone/aucreshape-s13e-code"
    assert (out / "code.tar").stat().st_size > 0


# -------------------------------------------------------------------------------- the analysis


def _write_runs(root: Path, effect: float, splits: tuple[int, ...] = (1, 2, 3, 4)) -> None:
    """Saved scores where ``ar_band_normal`` ranks normals higher by ``effect`` logits."""
    rng = np.random.default_rng(0)
    rows = []
    for split in splits:
        y_normal = np.zeros(2000, dtype=bool)
        y_normal[100:] = True
        base = rng.normal(size=2000) + 2.0 * y_normal
        for arm in ft.ARMS:
            scores = base + (effect * y_normal if arm == "ar_band_normal" else 0.0)
            key = f"{arm}_{split}"
            np.savez(root / f"{key}.npz", y_normal=y_normal, test_0=base, test_20=scores)
            rows.append({"key": key, "arm": arm, "split_seed": split, "status": "ok"})
    rows.append({"key": "matched_band_fraud_9", "arm": "matched_band_fraud", "split_seed": 9,
                 "status": "error"})  # fmt: skip
    (root / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_metrics_read_both_directions() -> None:
    y_normal = np.array([False] * 100 + [True] * 900)
    scores = np.where(y_normal, 1.0, -1.0)  # perfect separation
    got = ft.metrics_of(scores, y_normal)
    assert got["auc"] == pytest.approx(1.0)
    for spec in ft.READ_SPECIFICITIES:
        assert got[f"sens_normal@{spec:g}"] == pytest.approx(1.0)
        assert got[f"recall_fraud@{spec:g}"] == pytest.approx(1.0)


def test_contrasts_are_zero_for_identical_arms_and_count_failures(tmp_path: Path) -> None:
    _write_runs(tmp_path, effect=0.0)
    report = ft.analyse(tmp_path)
    assert report["failed"] == ["matched_band_fraud_9"]
    contrast = report["contrasts"]["ar_sum_normal - ce"]
    assert contrast["splits"] == 4
    for metric in ("auc", "sens_normal@0.98", "recall_fraud@0.99"):
        assert contrast[metric]["mean"] == pytest.approx(0.0)
        assert contrast[metric]["low"] == pytest.approx(0.0)
        assert contrast[metric]["high"] == pytest.approx(0.0)


def test_contrasts_show_a_gain_in_points(tmp_path: Path) -> None:
    _write_runs(tmp_path, effect=3.0)
    report = ft.analyse(tmp_path)
    gain = report["contrasts"]["ar_band_normal - ce"]["sens_normal@0.98"]
    assert gain["mean"] > 10.0  # points, not fractions
    assert gain["low"] > 0.0
    control = report["contrasts"]["ar_band_normal - matched_band_normal"]["sens_normal@0.98"]
    assert control["mean"] == pytest.approx(gain["mean"])
    assert report["contrasts"]["ar_band_fraud - ce"]["auc"]["mean"] == pytest.approx(0.0)


def test_interval_is_the_wider_of_t_and_bootstrap(tmp_path: Path) -> None:
    values = [1.0, 2.0, 4.0, -1.0, 3.0]
    low, high = ft.interval(values)
    from benchmarks.review.stats import paired_t_interval

    t_low, t_high = paired_t_interval(values)
    assert low <= t_low
    assert high >= t_high


def test_markdown_says_it_is_descriptive(tmp_path: Path) -> None:
    _write_runs(tmp_path, effect=1.0)
    text = ft.markdown(ft.analyse(tmp_path))
    assert "descriptive" in text.lower()
    assert "ar_band_normal - matched_band_normal" in text
    assert "matched_band_fraud_9" in text
    assert text.isascii()
