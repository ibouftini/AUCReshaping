"""Secondary study 1 (S13e): fine-tune the credit-card baseline with AUCReshaping.

A replication, not a primary claim; the design was fixed before any run.
Per split, the paper's baseline (S13a A8's ``momentum_0``: SGD, lr 0.01, no momentum, weight 5
on normal, 200 epochs) is trained once, then every arm fine-tunes a copy of it for 20 epochs
with the same seed, so only the loss differs. Arms: the baseline loss continued; AUCReshaping
with the paper's Table 7 boosts (0.2 at specificities 0.90 to 0.99), ``band`` or ``sum``, with
normal (the paper's direction) or fraud boosted; and mass-matched random controls of the two
``band`` arms. Results are descriptive: per-split differences from ``ce`` in points, with the
wider of a paired t and a split bootstrap interval.

Paper convention: normal = label 1 and the model outputs a normality logit. Boosting fraud
flips the logit and the labels; the class weights stay 5 on normal and 1 on fraud.

Commands::

    python -m benchmarks.review.cc_finetune bundle --user USER --out DIR
    python -m benchmarks.review.cc_finetune make --user USER --out DIR --shards 3 [--smoke]
    python -m benchmarks.review.cc_finetune worker --shard I --shards N [--smoke]   # in a kernel
    python -m benchmarks.review.cc_finetune analyse --root DIR [--epoch 20]
"""

from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import math
import multiprocessing
import os
import platform
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from aucreshape import AUCReshapingLoss, ThresholdTracker, boost_values, metrics
from benchmarks.review import cc_reconcile as cc
from benchmarks.review import xray
from benchmarks.review.stats import paired_t_interval

SPLITS: tuple[int, ...] = tuple(range(2000, 2010))
FINETUNE_EPOCHS = 20
CHECKPOINTS: tuple[int, ...] = (5, 10, 20)
SPECIFICITIES: tuple[float, ...] = (0.90, 0.92, 0.95, 0.98, 0.99)  # the paper's Table 7
BOOST = 0.2
MIN_RATIO = 0.1
READ_SPECIFICITIES: tuple[float, ...] = (0.98, 0.99, 0.9999)
BASE = next(config for config in cc.CONFIGS if config.name == "momentum_0")
ARMS: tuple[str, ...] = (
    "ce",
    "ar_band_normal",
    "ar_sum_normal",
    "ar_band_fraud",
    "ar_sum_fraud",
    "matched_band_normal",
    "matched_band_fraud",
)
CONTROLS: dict[str, str] = {
    "ar_band_normal": "matched_band_normal",
    "ar_band_fraud": "matched_band_fraud",
}
BUNDLE_SLUG = "aucreshape-s13e-code"  # not aucreshape-s13c-code: the confirmatory kernels pin it
CREDIT_CARD = "mlg-ulb/creditcardfraud"
N_BOOT = 2000


def finetune_seed(split_seed: int) -> int:
    """Return the seed every arm of a split fine-tunes with."""
    return split_seed + 1


def shard(splits: Sequence[int], index: int, shards: int) -> list[int]:
    """Return the splits of one kernel."""
    return list(splits[index::shards])


# ------------------------------------------------------------------------------------- losses


def view(z: Tensor, normal: Tensor, boosted: str) -> tuple[Tensor, Tensor]:
    """Return the logits and labels the loss sees, with the boosted class as label 1.

    Parameters
    ----------
    z : Tensor, shape (N,)
        Normality logits.
    normal : Tensor, shape (N,)
        1 for normal, 0 for fraud.
    boosted : {"normal", "fraud"}
        The class that is label 1.

    Returns
    -------
    logits, targets : Tensor, shape (N,)
        ``z`` and ``normal``, or ``-z`` and ``1 - normal``.
    """
    if boosted == "normal":
        return z, normal
    if boosted == "fraud":
        return -z, 1.0 - normal
    raise ValueError(f"boosted must be 'normal' or 'fraud'; got {boosted!r}.")


def class_weights(boosted: str) -> tuple[float, float]:
    """Return ``pos_weight`` and the loss scale that keep weight 5 on normal and 1 on fraud."""
    if boosted == "normal":
        return BASE.pos_weight, 1.0
    if boosted == "fraud":
        return 1.0 / BASE.pos_weight, BASE.pos_weight
    raise ValueError(f"boosted must be 'normal' or 'fraud'; got {boosted!r}.")


def min_negatives(negatives_per_epoch: int) -> int:
    """Return the tracker's minimum count: one epoch's reference scores, capped at the default."""
    default = math.ceil(10.0 / (1.0 - max(SPECIFICITIES)) - 1e-9)
    return min(negatives_per_epoch, default)


@dataclass
class Arm:
    """One arm's loss, the class it boosts, its loss scale and its threshold tracker."""

    name: str
    loss: nn.Module
    boosted: str
    scale: float
    tracker: ThresholdTracker | None


def arm_loss(name: str, start_logits: Tensor, normal: Tensor, seed: int) -> Arm:
    """Build one arm, with thresholds seeded from the start model's training scores.

    Parameters
    ----------
    name : str
        One of ``ARMS``.
    start_logits : Tensor, shape (N,)
        The start model's normality logits on every training row, in eval mode.
    normal : Tensor, shape (N,)
        Training labels, 1 for normal.
    seed : int
        Seed of a control's recipients.

    Returns
    -------
    Arm
        The arm.
    """
    if name not in ARMS:
        raise ValueError(f"Unknown arm {name!r}; expected one of {ARMS}.")
    if name == "ce":
        weight = torch.tensor(BASE.pos_weight)
        return Arm(name, nn.BCEWithLogitsLoss(pos_weight=weight), "normal", 1.0, None)
    kind, combine, boosted = name.split("_")
    pos_weight, scale = class_weights(boosted)
    logits, targets = view(start_logits.detach(), normal, boosted)
    base = AUCReshapingLoss(
        list(SPECIFICITIES),
        boost=BOOST,
        mode="prob",
        combine=combine,  # type: ignore[arg-type]
        pos_weight=pos_weight,
        strategy="epoch",
        min_negatives=min_negatives(int((targets < 0.5).sum())),
        min_ratio=MIN_RATIO,
    )
    base.tracker.calibrate(logits, targets)
    loss: nn.Module = base if kind == "ar" else xray.MatchedBoost(base, rule="random", seed=seed)
    return Arm(name, loss, boosted, scale, base.tracker)


def _measure(arm: Arm, logits: Tensor, targets: Tensor) -> tuple[float, float, float]:
    """Return the batch's extra gradient mass, BCE mass and boosted share of the boosted class.

    Call it after the loss: a control logs its own recipients then, and for AUCReshaping the
    thresholds the loss used are recomputed from the tracker state before its update.
    """
    if arm.tracker is None:
        return 0.0, 0.0, 0.0
    z = logits.detach()
    positive = targets > 0.5
    own = float((1.0 - torch.sigmoid(z))[positive].sum())
    count = max(1, int(positive.sum()))
    if isinstance(arm.loss, xray.MatchedBoost):
        return arm.loss.last_extra, own, int(arm.loss.last_boosted.sum()) / count
    raise AssertionError("AUCReshaping arms are measured before the loss.")


def _measure_before(arm: Arm, logits: Tensor, targets: Tensor) -> tuple[float, float, float]:
    """Measure an AUCReshaping arm with the thresholds it is about to use."""
    loss = arm.loss
    assert isinstance(loss, AUCReshapingLoss)
    z = logits.detach()
    positive = targets > 0.5
    thresholds = loss.tracker.active_thresholds()
    b = boost_values(z, targets, thresholds, loss._boost(), combine=loss.combine).reshape(z.shape)
    extra = float(xray.targeted_extra(loss, z, targets, thresholds))
    own = float((1.0 - torch.sigmoid(z))[positive].sum())
    share = int(((b > 0) & positive).sum()) / max(1, int(positive.sum()))
    return extra, own, share


# ------------------------------------------------------------------------------------ training


@dataclass
class Fit:
    """The outcome of training. ``scores`` maps an epoch to test normality logits, shape (M,)."""

    status: str = "ok"
    scores: dict[int, np.ndarray] = field(default_factory=dict)
    train_loss: list[float] = field(default_factory=list)
    strength: list[float] = field(default_factory=list)
    boosted_share: list[float] = field(default_factory=list)


def _test_scores(model: nn.Module, x_test: Tensor) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        scores: np.ndarray = model(x_test).squeeze(1).numpy().astype(np.float32)
    return scores


def fit(
    model: nn.Module,
    x: Tensor,
    normal: Tensor,
    arm: Arm,
    *,
    epochs: int,
    lr: float,
    seed: int,
    x_test: Tensor,
    checkpoints: Sequence[int],
) -> Fit:
    """Train ``model`` in place with SGD (no momentum) and keep test scores at the checkpoints.

    Parameters
    ----------
    model : nn.Module
        Maps features of shape (B, D) to normality logits of shape (B, 1).
    x : Tensor, shape (N, D)
        Training features.
    normal : Tensor, shape (N,)
        Training labels, 1 for normal.
    arm : Arm
        The loss.
    epochs, lr, seed : int, float, int
        Length, step size and the seed of the dropout and the batch order.
    x_test : Tensor, shape (M, D)
        Test features; they only pass through the model at the checkpoints.
    checkpoints : sequence of int
        Epochs whose test scores are kept.

    Returns
    -------
    Fit
        Status ``"ok"``, or ``"nonfinite"`` when the loss or the scores stop being finite.
    """
    torch.manual_seed(seed)
    order_generator = torch.Generator().manual_seed(seed)
    optimiser = torch.optim.SGD(model.parameters(), lr=lr, momentum=BASE.momentum)
    result = Fit()
    arm.loss.train()
    targeted = isinstance(arm.loss, AUCReshapingLoss)
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x), generator=order_generator)
        total, batches, extra, own, shares = 0.0, 0, 0.0, 0.0, []
        for i in range(0, len(order), BASE.batch_size):
            idx = order[i : i + BASE.batch_size]
            logits, targets = view(model(x[idx]).squeeze(1), normal[idx], arm.boosted)
            if targeted:
                measured = _measure_before(arm, logits, targets)
            loss = arm.scale * arm.loss(logits, targets)
            if not targeted:
                measured = _measure(arm, logits, targets)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            total += float(loss)
            batches += 1
            extra, own = extra + measured[0], own + measured[1]
            shares.append(measured[2])
        if arm.tracker is not None:
            arm.tracker.end_epoch()
        result.train_loss.append(total / batches)
        result.strength.append(extra / own if own > 0 else 0.0)
        result.boosted_share.append(float(np.mean(shares)))
        if not math.isfinite(total):
            result.status = "nonfinite"
            break
        if epoch in checkpoints:
            scores = _test_scores(model, x_test)
            if not np.isfinite(scores).all():
                result.status = "nonfinite"
                break
            result.scores[epoch] = scores
    return result


def run_split(
    features: np.ndarray,
    fraud: np.ndarray,
    split_seed: int,
    out: Path,
    *,
    arms: Sequence[str] = ARMS,
    base_epochs: int = BASE.epochs,
    finetune_epochs: int = FINETUNE_EPOCHS,
    checkpoints: Sequence[int] = CHECKPOINTS,
    n_test: int = 56_962,
    n_test_fraud: int = 101,
    lr: float | None = None,
) -> list[dict[str, Any]]:
    """Train the start model of one split, then fine-tune a copy of it with every arm.

    Parameters
    ----------
    features : ndarray, shape (N, D)
        Raw features.
    fraud : ndarray of bool, shape (N,)
        Fraud flags.
    split_seed : int
        Seed of the split and of the start model.
    out : Path
        Folder of the score files ``{key}.npz``.
    arms : sequence of str
        Arms to run, from ``ARMS``.
    base_epochs, finetune_epochs : int
        Lengths of the start training and of each fine-tuning.
    checkpoints : sequence of int
        Fine-tuning epochs whose test scores are kept; ``test_0`` is the start model's.
    n_test, n_test_fraud : int
        Test-set size and its frauds (the paper's Table 2 by default).
    lr : float, optional
        Step size of both stages; the baseline's 0.01 by default.

    Returns
    -------
    list of dict
        One row for the start model (``start_{split}``), then one per arm (``{arm}_{split}``).
        A failing arm gives an ``error`` row and the others still run.
    """
    out.mkdir(parents=True, exist_ok=True)
    step = BASE.lr if lr is None else lr
    train, test = cc.paper_split(fraud, split_seed, n_test=n_test, n_test_fraud=n_test_fraud)
    x_train, x_test = cc.standardise(features[train], features[test])
    x, xt = torch.from_numpy(x_train), torch.from_numpy(x_test)
    normal = torch.from_numpy(~fraud[train]).float()
    y_normal = ~fraud[test]
    sizes = {"n_train": len(train), "n_test": len(test), "n_test_fraud": int(fraud[test].sum())}
    common = {"split_seed": split_seed, **sizes}

    torch.manual_seed(split_seed)
    start_model = cc.mlp(x.shape[1], BASE.widths, BASE.dropout)
    started = time.perf_counter()
    ce = arm_loss("ce", torch.zeros(1), torch.zeros(1), seed=0)
    base = fit(
        start_model, x, normal, ce, epochs=base_epochs, lr=step, seed=split_seed,
        x_test=xt, checkpoints=(base_epochs,),
    )  # fmt: skip
    start_row: dict[str, Any] = {
        "key": f"start_{split_seed}", "arm": "start", **common, "status": base.status,
        "seconds": time.perf_counter() - started, "train_loss": base.train_loss,
    }  # fmt: skip
    rows = [start_row]
    if base.status != "ok":
        rows += [
            {"key": f"{name}_{split_seed}", "arm": name, **common, "status": "nonfinite",
             "error": "the start model is not finite", "seconds": 0.0, "train_loss": []}
            for name in arms
        ]  # fmt: skip
        return rows
    start_scores = base.scores[base_epochs]
    saved: dict[str, Any] = {"y_normal": y_normal, f"test_{base_epochs}": start_scores}
    np.savez_compressed(out / f"start_{split_seed}.npz", **saved)
    start_model.eval()
    with torch.inference_mode():
        start_logits = start_model(x).squeeze(1)
    seed = finetune_seed(split_seed)
    for name in arms:
        key = f"{name}_{split_seed}"
        row: dict[str, Any] = {"key": key, "arm": name, **common, "finetune_seed": seed}
        started = time.perf_counter()
        try:
            arm = arm_loss(name, start_logits, normal, seed=seed)
            model = copy.deepcopy(start_model)
            result = fit(
                model, x, normal, arm, epochs=finetune_epochs, lr=step, seed=seed,
                x_test=xt, checkpoints=checkpoints,
            )  # fmt: skip
        except Exception as error:  # every run counts: a failure is a result
            row.update(status="error", error=repr(error), seconds=0.0, train_loss=[])
            rows.append(row)
            continue
        row.update(
            status=result.status,
            seconds=time.perf_counter() - started,
            train_loss=result.train_loss,
            strength=result.strength,
            boosted_share=result.boosted_share,
        )
        if arm.tracker is not None:
            row["min_negatives"] = arm.tracker._min_negatives
        arrays: dict[str, Any] = {"y_normal": y_normal, "test_0": start_scores}
        arrays.update({f"test_{epoch}": scores for epoch, scores in result.scores.items()})
        np.savez_compressed(out / f"{key}.npz", **arrays)
        rows.append(row)
    return rows


# ------------------------------------------------------------------------------------- kernels


def worker_plan(index: int, shards: int, smoke: bool) -> dict[str, Any]:
    """Return what one kernel runs: its splits, the lengths and the checkpoints."""
    if smoke:
        return {"splits": [SPLITS[0]], "base_epochs": 2, "finetune_epochs": 2, "checkpoints": [2]}
    return {
        "splits": shard(SPLITS, index, shards),
        "base_epochs": BASE.epochs,
        "finetune_epochs": FINETUNE_EPOCHS,
        "checkpoints": list(CHECKPOINTS),
    }


_FEATURES: np.ndarray | None = None
_FRAUD: np.ndarray | None = None
_OUT: Path | None = None
_PLAN: dict[str, Any] = {}


def _init(features: np.ndarray, fraud: np.ndarray, out: Path, plan: dict[str, Any]) -> None:
    global _FEATURES, _FRAUD, _OUT, _PLAN
    _FEATURES, _FRAUD, _OUT, _PLAN = features, fraud, out, plan
    torch.set_num_threads(1)


def _execute(split_seed: int) -> list[dict[str, Any]]:
    assert _FEATURES is not None
    assert _FRAUD is not None
    assert _OUT is not None
    try:
        return run_split(
            _FEATURES, _FRAUD, split_seed, _OUT,
            base_epochs=_PLAN["base_epochs"], finetune_epochs=_PLAN["finetune_epochs"],
            checkpoints=_PLAN["checkpoints"],
        )  # fmt: skip
    except Exception as error:  # every run counts: a failure is a result
        return [{"key": f"split_{split_seed}", "arm": "split", "split_seed": split_seed,
                 "status": "error", "error": repr(error)}]  # fmt: skip


def run_worker(index: int, shards: int, smoke: bool, out: Path) -> None:
    """Run one kernel's splits, one process per split up to 4, appending to ``runs.jsonl``."""
    import pandas as pd  # type: ignore[import-untyped]

    out.mkdir(parents=True, exist_ok=True)
    path = Path(sorted(glob.glob("/kaggle/input/**/creditcard.csv", recursive=True))[0])
    frame = pd.read_csv(path)
    if len(frame) != 284_807 or int(frame["Class"].sum()) != 492:
        raise RuntimeError("Unexpected credit-card data: expected 284,807 rows and 492 frauds.")
    features = frame.drop(columns="Class").to_numpy(dtype=np.float32)
    fraud = frame["Class"].to_numpy().astype(bool)
    extra = {
        "data": hashlib.sha256(path.read_bytes()).hexdigest(),
        "code": os.environ.get("AUCRESHAPE_CODE", ""),
        "host": platform.node(),
        "torch": torch.__version__,
        "cpus": os.cpu_count(),
        "smoke": smoke,
    }
    plan = worker_plan(index, shards, smoke)
    workers = max(1, min(4, os.cpu_count() or 1, len(plan["splits"])))
    context = multiprocessing.get_context("fork")
    started = time.perf_counter()
    with (
        context.Pool(workers, _init, (features, fraud, out, plan)) as pool,
        (out / "runs.jsonl").open("a") as log,
    ):
        for rows in pool.imap_unordered(_execute, plan["splits"]):
            for row in rows:
                log.write(json.dumps({**row, **extra}) + "\n")
                print(row["key"], row["status"], round(row.get("seconds", 0.0)), flush=True)
            log.flush()
    meta = {"shard": index, "workers": workers, "seconds": time.perf_counter() - started, **plan}
    (out / "kernel_meta.json").write_text(json.dumps(meta))


KERNEL = """# A private, offline CPU kernel. The code comes from the attached bundle.
import hashlib, os, subprocess, sys
from pathlib import Path

found = sorted(Path("/kaggle/input").rglob("src/aucreshape/__init__.py"))
bundle = found[0].parents[2]
code = hashlib.sha256((bundle / "code_manifest.txt").read_bytes()).hexdigest()
env = dict(os.environ, PYTHONPATH=f"{{bundle / 'src'}}:{{bundle}}", AUCRESHAPE_CODE=code)
args = {args}
command = [sys.executable, "-m", "benchmarks.review.cc_finetune", *args]
sys.exit(subprocess.run(command, env=env).returncode)
"""


def make_code_bundle(source: Path, out: Path, user: str) -> Path:
    """Write the code as its own private dataset (``aucreshape-s13e-code``)."""
    return xray.make_bundle(source, out, user, slug=BUNDLE_SLUG)


def make_kernel(root: Path, user: str, index: int, shards: int, *, smoke: bool = False) -> Path:
    """Write one private, offline CPU kernel; return its folder."""
    slug = "aucreshape-s13e-cc-smoke" if smoke else f"aucreshape-s13e-cc-{index}"
    folder = root / slug
    folder.mkdir(parents=True, exist_ok=True)
    args = [
        "worker",
        "--shard",
        str(index),
        "--shards",
        str(shards),
        *(["--smoke"] if smoke else []),
    ]
    (folder / "kernel.py").write_text(KERNEL.format(args=json.dumps(args)))
    meta = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [CREDIT_CARD, f"{user}/{BUNDLE_SLUG}"],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return folder


# ------------------------------------------------------------------------------------ analysis


def metrics_of(scores: np.ndarray, y_normal: np.ndarray) -> dict[str, float]:
    """Return AUC and sensitivity at ``READ_SPECIFICITIES`` in both directions, as fractions.

    Parameters
    ----------
    scores : ndarray, shape (M,)
        Test normality logits.
    y_normal : ndarray of bool, shape (M,)
        True for normal.

    Returns
    -------
    dict of str to float
        ``auc``, ``sens_normal@{s}`` (normal, specificity on fraud: the paper's) and
        ``recall_fraud@{s}`` (fraud, specificity on normal).
    """
    z = torch.from_numpy(scores.astype(np.float64))
    y = torch.from_numpy(y_normal).double()
    specs = list(READ_SPECIFICITIES)
    out = {"auc": float(metrics.partial_auc(z, y))}
    paper = metrics.sensitivity_at_specificity(z, y, specs).tolist()
    flipped = metrics.sensitivity_at_specificity(-z, 1.0 - y, specs).tolist()
    for spec, a, b in zip(specs, paper, flipped, strict=True):
        out[f"sens_normal@{spec:g}"] = float(a)
        out[f"recall_fraud@{spec:g}"] = float(b)
    return out


def interval(values: Sequence[float], seed: int = 0) -> tuple[float, float]:
    """Return the wider of the 95% paired t interval and a percentile bootstrap over splits."""
    if len(values) < 2:
        return math.nan, math.nan
    array = np.asarray(values, dtype=float)
    t_low, t_high = paired_t_interval(values)
    rng = np.random.default_rng(seed)
    means = array[rng.integers(0, len(array), size=(N_BOOT, len(array)))].mean(axis=1)
    b_low, b_high = np.quantile(means, [0.025, 0.975])
    return min(t_low, float(b_low)), max(t_high, float(b_high))


def contrast_names() -> list[tuple[str, str]]:
    """Return the contrasts: each arm minus ``ce``, then each AUCReshaping arm minus its control."""
    return [(arm, "ce") for arm in ARMS[1:]] + list(CONTROLS.items())


def analyse(root: Path, epoch: int = FINETUNE_EPOCHS) -> dict[str, Any]:
    """Read every run under ``root`` at one fine-tuning epoch and compute the contrasts.

    Parameters
    ----------
    root : Path
        Folder holding ``runs.jsonl`` files and the score files next to them.
    epoch : int, default 20
        The fine-tuning epoch to read.

    Returns
    -------
    dict
        ``failed`` (keys of runs that are not ``ok``), ``arms`` (per arm and metric, the mean
        over splits and the values per split, as fractions) and ``contrasts`` (per contrast
        and metric, the mean, interval and per-split differences, in points).
    """
    per_arm: dict[str, dict[int, dict[str, float]]] = {}
    failed: list[str] = []
    runs = 0
    for path in sorted(root.rglob("runs.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["arm"] == "start":
                continue
            runs += 1
            if row["status"] != "ok":
                failed.append(row["key"])
                continue
            with np.load(path.parent / f"{row['key']}.npz") as saved:
                values = metrics_of(saved[f"test_{epoch}"], saved["y_normal"])
            per_arm.setdefault(row["arm"], {})[row["split_seed"]] = values
    names = sorted({name for arm in per_arm.values() for v in arm.values() for name in v})
    arms = {
        arm: {
            name: {
                "mean": float(np.mean([v[name] for v in splits.values()])),
                "per_split": {s: v[name] for s, v in sorted(splits.items())},
            }
            for name in names
        }
        for arm, splits in per_arm.items()
    }
    contrasts: dict[str, Any] = {}
    for a, b in contrast_names():
        common = sorted(set(per_arm.get(a, {})) & set(per_arm.get(b, {})))
        entry: dict[str, Any] = {"splits": len(common)}
        for name in names:
            diffs = [100.0 * (per_arm[a][s][name] - per_arm[b][s][name]) for s in common]
            low, high = interval(diffs)
            entry[name] = {
                "mean": float(np.mean(diffs)) if diffs else math.nan,
                "low": low,
                "high": high,
                "per_split": dict(zip(common, diffs, strict=True)),
            }
        contrasts[f"{a} - {b}"] = entry
    return {"epoch": epoch, "runs": runs, "failed": sorted(failed), "arms": arms,
            "contrasts": contrasts}  # fmt: skip


def markdown(report: dict[str, Any]) -> str:
    """Return the report as Markdown: descriptive, no claim labels."""
    lines = [
        f"# Credit card, fine-tuning with AUCReshaping (epoch {report['epoch']})",
        "",
        "Secondary study 1. Descriptive: a replication, not a primary claim, and no claim rule.",
        "Differences from the other arm in points, mean over splits, with the wider of a paired t",
        "and a split-bootstrap 95% interval.",
        "",
        f"Runs: {report['runs']}. Failed: {', '.join(report['failed']) or 'none'}.",
        "",
    ]
    metric_names = ["auc", *(f"sens_normal@{s:g}" for s in READ_SPECIFICITIES),
                    *(f"recall_fraud@{s:g}" for s in READ_SPECIFICITIES)]  # fmt: skip
    lines += ["| Contrast | Splits | " + " | ".join(metric_names) + " |"]
    lines += ["|---|---|" + "---|" * len(metric_names)]
    for name, entry in report["contrasts"].items():
        cells = []
        for metric in metric_names:
            value = entry.get(metric)
            if value is None or not math.isfinite(value["mean"]):
                cells.append("n/a")
                continue
            low, high = value["low"], value["high"]
            band = f" ({low:+.2f} to {high:+.2f})" if math.isfinite(low) else ""
            cells.append(f"{value['mean']:+.2f}{band}")
        lines.append(f"| {name} | {entry['splits']} | " + " | ".join(cells) + " |")
    lines += ["", "Means per arm (fractions):", ""]
    lines += ["| Arm | " + " | ".join(metric_names) + " |", "|---|" + "---|" * len(metric_names)]
    for arm in ARMS:
        if arm in report["arms"]:
            means = [f"{report['arms'][arm][m]['mean']:.3f}" for m in metric_names]
            lines.append(f"| {arm} | " + " | ".join(means) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    bundle = sub.add_parser("bundle")
    bundle.add_argument("--user", required=True)
    bundle.add_argument("--out", type=Path, required=True)
    make = sub.add_parser("make")
    make.add_argument("--user", required=True)
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--shards", type=int, default=3)
    make.add_argument("--smoke", action="store_true")
    worker = sub.add_parser("worker")
    worker.add_argument("--shard", type=int, required=True)
    worker.add_argument("--shards", type=int, required=True)
    worker.add_argument("--smoke", action="store_true")
    worker.add_argument("--out", type=Path, default=Path("/kaggle/working/results"))
    report = sub.add_parser("analyse")
    report.add_argument("--root", type=Path, required=True)
    report.add_argument("--epoch", type=int, default=FINETUNE_EPOCHS)
    args = parser.parse_args()
    if args.command == "bundle":
        print(make_code_bundle(Path(__file__).resolve().parents[2], args.out, args.user))
    elif args.command == "make":
        if args.smoke:
            print(make_kernel(args.out, args.user, 0, 1, smoke=True))
        else:
            for index in range(args.shards):
                print(make_kernel(args.out, args.user, index, args.shards))
    elif args.command == "worker":
        run_worker(args.shard, args.shards, args.smoke, args.out)
    else:
        result = analyse(args.root, args.epoch)
        (args.root / f"report_epoch{args.epoch}.json").write_text(json.dumps(result, indent=2))
        text = markdown(result)
        (args.root / f"report_epoch{args.epoch}.md").write_text(text)
        print(text)


if __name__ == "__main__":
    main()
