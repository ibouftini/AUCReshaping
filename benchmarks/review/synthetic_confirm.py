"""Secondary study 2 (S13e): do the fine-tuning lab's conclusions hold on fresh seeds?

The design and its predictions were fixed before any run.
S-6, S-7 and S-8, every level in both of the lab's regimes, on 20 fresh seeds. Nothing is tuned:
each arm uses the setting that the lab's extended run chose (``FROZEN``). In the ``paper`` regime
the lab mostly chose a boost so gentle that its random control nearly copies it, so AUCReshaping
at the stronger ``band`` r = 0.1 and its own control are added there. One scenario level is also
fine-tuned for 60 epochs, to see whether its gain is only faster training.

Synthetic data, with scenarios and settings chosen after seeing the lab's results.

Commands::

    python -m benchmarks.review.synthetic_confirm bundle --user USER --out DIR
    python -m benchmarks.review.synthetic_confirm make --user USER --out DIR --shards 2 [--smoke]
    python -m benchmarks.review.synthetic_confirm worker --index I --shards N [--smoke]
    python -m benchmarks.review.synthetic_confirm analyse --root DIR --lab DIR
"""

from __future__ import annotations

import argparse
import functools
import json
import multiprocessing
import os
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from benchmarks.review import analysis, boost_strength, e1, reanalysis, runner, stats, xray
from benchmarks.review import finetune_lab as lab

TARGET = lab.TARGET
SCENARIOS = ("S-6", "S-7", "S-8")
REGIMES = ("rare", "paper")
EPOCHS, LONG_EPOCHS = 20, 60
SMOKE_SEEDS = (1990, 1991)
BUNDLE_SLUG = "aucreshape-s13e-synth-code"
SIX = {"combine": "band", "min_ratio": 0.1}  # about 6x on the chest X-ray pilot, as for P1
DIAGNOSTICS = ("boosted_fraction", "recipient_overlap")
LEAD = ("S-6", "linear_2000")
LOSS = ("S-6", "mlp_256_256_2000", "rare")

# (scenario, level, regime): how boosts combine, the floor r, and weighted BCE's factor.
FROZEN: dict[tuple[str, str, str], tuple[str, float, float]] = {
    ("S-6", "linear_2000", "rare"): ("sum", 0.02, 2.0),
    ("S-6", "linear_2000", "paper"): ("sum", 0.02, 64.0),
    ("S-6", "mlp_32_2000", "rare"): ("sum", 0.02, 2.0),
    ("S-6", "mlp_32_2000", "paper"): ("band", 0.9, 1.1),
    ("S-6", "mlp_256_256_2000", "rare"): ("sum", 0.02, 32.0),
    ("S-6", "mlp_256_256_2000", "paper"): ("band", 0.9, 1.1),
    ("S-6", "linear_20000", "rare"): ("band", 0.1, 32.0),
    ("S-6", "linear_20000", "paper"): ("band", 0.5, 2.0),
    ("S-6", "mlp_32_20000", "rare"): ("sum", 0.05, 8.0),
    ("S-6", "mlp_32_20000", "paper"): ("band", 0.9, 1.1),
    ("S-6", "mlp_256_256_20000", "rare"): ("sum", 0.05, 4.0),
    ("S-6", "mlp_256_256_20000", "paper"): ("band", 0.75, 1.1),
    ("S-7", "200_0.1", "rare"): ("sum", 0.02, 16.0),
    ("S-7", "200_0.1", "paper"): ("band", 0.9, 1.1),
    ("S-7", "200_0.02", "rare"): ("sum", 0.02, 64.0),
    ("S-7", "200_0.02", "paper"): ("band", 0.9, 1.1),
    ("S-7", "200_0.005", "rare"): ("sum", 0.02, 64.0),
    ("S-7", "200_0.005", "paper"): ("band", 0.9, 1.1),
    ("S-7", "50_0.02", "rare"): ("band", 0.9, 16.0),
    ("S-7", "50_0.02", "paper"): ("band", 0.9, 2.0),
    ("S-7", "1000_0.02", "rare"): ("sum", 0.02, 8.0),
    ("S-7", "1000_0.02", "paper"): ("sum", 0.25, 1.25),
    ("S-8", "0.02", "rare"): ("sum", 0.05, 8.0),
    ("S-8", "0.02", "paper"): ("band", 0.9, 1.1),
    ("S-8", "0.05", "rare"): ("sum", 0.05, 8.0),
    ("S-8", "0.05", "paper"): ("band", 0.9, 1.1),
    ("S-8", "0.1", "rare"): ("sum", 0.05, 8.0),
    ("S-8", "0.1", "paper"): ("band", 0.9, 1.1),
}


@dataclass(frozen=True)
class Job:
    """One scenario level in one regime, at one fine-tuning length."""

    name: str
    level: Any
    regime: str
    epochs: int = EPOCHS

    @property
    def tag(self) -> str:
        """The level's name, as the lab wrote it."""
        return lab.level_key(self.level)

    @property
    def key(self) -> str:
        """A unique name for the job."""
        return f"{self.name}|{self.tag}|{self.regime}|{self.epochs}"


@dataclass(frozen=True)
class Settings:
    """What a run may vary: the study uses the defaults, the smoke run and tests do not."""

    seeds: tuple[int, ...] = tuple(range(2000, 2020))
    n_boot: int = 2000
    scale: float = 1.0
    pretrain_epochs: int | None = None  # the scenario's own length


def smoke_settings() -> Settings:
    """Return a full-size run on two seeds outside the study, to check every job and time it."""
    return Settings(seeds=SMOKE_SEEDS, n_boot=20)


def plan() -> list[Job]:
    """Return the 30 jobs, the slowest first so that shards and workers share them evenly."""
    jobs = [
        Job(name, level, regime)
        for name in SCENARIOS
        for level in e1.EXPERIMENTS[name].levels
        for regime in REGIMES
    ]
    lead = [job for job in jobs if (job.name, job.tag) == LEAD]
    jobs += [Job(job.name, job.level, job.regime, LONG_EPOCHS) for job in lead]
    slow = ("mlp_256_256_20000", "mlp_256_256_2000", "1000_0.02", "200_0.005")
    return sorted(
        jobs,
        key=lambda j: slow.index(j.tag) if j.tag in slow else len(slow) - (j.epochs > EPOCHS),
    )


def arms(job: Job) -> dict[str, tuple[str, dict[str, Any]]]:
    """Return each arm's loss and its frozen setting, the reference first."""
    combine, ratio, factor = FROZEN[job.name, job.tag, job.regime]
    chosen = {"combine": combine, "min_ratio": ratio}
    out: dict[str, tuple[str, dict[str, Any]]] = {
        "ce": ("ce", {}),
        "aucreshape": ("aucreshape", chosen),
        "weighted_bce": ("weighted_bce", {"factor": factor}),
        "matched_random": ("matched_random", chosen),
        "matched_above": ("matched_above", chosen),
    }
    if job.regime == "paper":
        out["aucreshape_6x"] = ("aucreshape", dict(SIX))
        out["matched_random_6x"] = ("matched_random", dict(SIX))
    return out


def contrast_pairs(job: Job) -> list[tuple[str, str]]:
    """Return the (arm, minus) pairs compared in one job."""
    pairs = [
        ("aucreshape", other) for other in ("ce", "weighted_bce", "matched_random", "matched_above")
    ]
    if job.regime == "paper":
        pairs += [("aucreshape_6x", o) for o in ("ce", "weighted_bce", "matched_random_6x")]
    return pairs


def finetune(
    v: lab.View,
    spec: runner.RunSpec,
    state: dict[str, Tensor],
    arm: str,
    params: dict[str, Any],
    seed: int,
    epochs: int,
) -> dict[str, Any]:
    """Fine-tune as ``finetune_lab.finetune`` does, and also keep the validation scores.

    The lab's function returns test scores alone, and stays as it ran. A test checks that the two
    give identical scores.

    Returns
    -------
    dict
        ``epoch`` of the highest validation sensitivity and its ``val_sens``; ``val`` and
        ``test``, the scores at that epoch, shape (V,) and (T,); ``val_at_start``;
        ``boosted_fraction`` and ``recipient_overlap``.
    """
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 1)
    model = runner.make_model(spec, v.x_train.shape[1])
    model.load_state_dict(state)
    learning_rate = lab.Settings().finetune_lr
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_fn = lab._loss(arm, params, v, seed)
    tracker = getattr(loss_fn, "tracker", None)
    if tracker is not None:
        tracker.update(runner.predict(model, v.x_train), v.y_train)
    start = runner.predict(model, v.x_val)
    batch = lab.finetune_batch(len(v.x_train))
    best = (-1.0, 0, start, runner.predict(model, v.x_test))
    shares, overlaps = [], []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_fn.train()
        order = torch.randperm(len(v.x_train), generator=generator)
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            loss = loss_fn(model(v.x_train[idx]).squeeze(-1), v.y_train[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            share = xray._boosted_share(loss_fn)
            if share is not None:
                shares.append(share)
            if isinstance(loss_fn, xray.MatchedBoost) and loss_fn.last_boosted.any():
                overlaps.append(loss_fn.last_overlap)
        val = runner.predict(model, v.x_val)
        sens = analysis.sens_at_spec(val.numpy(), v.y_val.numpy(), TARGET)
        if sens > best[0]:
            best = (sens, epoch, val, runner.predict(model, v.x_test))
    return {
        "val_sens": best[0],
        "epoch": best[1],
        "val": best[2],
        "test": best[3],
        "val_at_start": start,
        "boosted_fraction": float(np.mean(shares)) if shares else None,
        "recipient_overlap": float(np.mean(overlaps)) if overlaps else None,
    }


def joint_bootstrap(
    labels: Sequence[np.ndarray],
    scores: dict[str, list[np.ndarray]],
    pairs: Sequence[tuple[str, str]],
    n_boot: int,
    seed: int = 0,
) -> dict[tuple[str, str], stats.Estimate]:
    """Return ``stats.two_level_bootstrap`` for several pairs of arms, reading each arm once.

    Every seed has its own test set, so each is one group holding one seed. The random draws are
    the pairwise function's, so the results are identical to calling it per pair.

    Parameters
    ----------
    labels : sequence of ndarray, each shape (T,)
        Test labels per seed.
    scores : dict of str to list of ndarray, each shape (T,)
        Test scores per arm and seed.
    pairs : sequence of (str, str)
        The (arm, minus) pairs.
    n_boot : int
        Number of replicates.
    seed : int, default 0
        Seed of the draws.

    Returns
    -------
    dict
        The estimate of arm minus ``minus`` for each pair, as fractions.
    """

    def read(s: np.ndarray, y: np.ndarray) -> float:
        return analysis.sens_at_spec(s, y, TARGET)

    point = {
        arm: np.array([read(s, y) for s, y in zip(runs, labels, strict=True)])
        for arm, runs in scores.items()
    }
    rng = np.random.default_rng(seed)
    count = len(labels)
    reps: dict[tuple[str, str], list[np.floating[Any]]] = {pair: [] for pair in pairs}
    for _ in range(n_boot):
        drawn: dict[str, list[float]] = {arm: [] for arm in scores}
        for group in rng.integers(count, size=count):
            idx = stats.stratified_indices(labels[group], rng)
            y = labels[group][idx]
            for arm, runs in scores.items():
                drawn[arm].append(read(runs[group][idx], y))
        for arm, minus in pairs:
            reps[arm, minus].append(
                np.mean([a - b for a, b in zip(drawn[arm], drawn[minus], strict=True)])
            )
    return {
        (arm, minus): stats._estimate(
            np.array(reps[arm, minus]), point[arm] - point[minus], level=0.95
        )
        for arm, minus in pairs
    }


def _mean(values: Sequence[float | None]) -> float | None:
    kept = [value for value in values if value is not None]
    return float(np.mean(kept)) if kept else None


def run_job(job: Job, settings: Settings) -> dict[str, Any]:
    """Run every arm of one job on every seed, and compare them.

    Returns
    -------
    dict
        Per arm and seed: ``sens``, read from the test ROC at 98% specificity;
        ``sens_val_threshold`` and ``realised_specificity``, at the threshold fixed on
        validation; and the selected ``epoch``. Per contrast: the difference in points with the
        wider of the bootstrap and paired t limits, and the larger p-value.
    """
    began = time.perf_counter()
    prepare = lab.Settings(pretrain_epochs=settings.pretrain_epochs, scale=settings.scale)
    chosen = arms(job)
    labels: list[np.ndarray] = []
    tests: dict[str, list[np.ndarray]] = {arm: [] for arm in chosen}
    read: dict[str, dict[str, list[Any]]] = {
        arm: {
            field: []
            for field in (
                "sens", "sens_val_threshold", "realised_specificity", "epoch", *DIAGNOSTICS,
            )
        }
        for arm in chosen
    }  # fmt: skip
    strength: dict[str, list[dict[str, float]]] = {
        arm: [] for arm, (loss, _) in chosen.items() if loss == "aucreshape"
    }
    for seed in settings.seeds:
        v, spec, state, _ = lab._prepare(job.name, job.level, job.regime, seed, prepare)
        y, y_val = v.y_test.numpy().astype(np.float32), v.y_val.numpy()
        labels.append(y)
        for arm, (loss, params) in chosen.items():
            out = finetune(v, spec, state, loss, params, seed, job.epochs)
            test = out["test"].numpy().astype(np.float32)
            tests[arm].append(test)
            sens, specificity = reanalysis.validation_threshold(
                out["val"].numpy().astype(np.float32), y_val, test, y, TARGET
            )
            row = read[arm]
            row["sens"].append(100 * analysis.sens_at_spec(test, y, TARGET))
            row["sens_val_threshold"].append(100 * sens)
            row["realised_specificity"].append(100 * specificity)
            for field in ("epoch", *DIAGNOSTICS):
                row[field].append(out[field])
            if arm in strength:
                strength[arm].append(
                    boost_strength.measure(
                        out["val_at_start"].numpy(), y_val,
                        lab.PAPER_BOOST["target_specificity"], lab.PAPER_BOOST["boost"],
                        combine=params["combine"], min_ratio=params["min_ratio"],
                    )
                )  # fmt: skip
    pairs = contrast_pairs(job)
    estimates = joint_bootstrap(labels, tests, pairs, settings.n_boot)
    return {
        "key": job.key,
        "name": job.name,
        "tag": job.tag,
        "regime": job.regime,
        "epochs": job.epochs,
        "status": "ok",
        "seeds": list(settings.seeds),
        "settings": {arm: params for arm, (_, params) in chosen.items()},
        "arms": {
            arm: {
                field: _mean(values) if field in DIAGNOSTICS else values
                for field, values in row.items()
            }
            for arm, row in read.items()
        },
        "contrasts": [_contrast(read, arm, minus, estimates[arm, minus]) for arm, minus in pairs],
        "strength": {
            arm: {k: float(np.mean([m[k] for m in rows])) for k in rows[0]}
            for arm, rows in strength.items()
        },
        "seconds": time.perf_counter() - began,
        "code": os.environ.get("AUCRESHAPE_CODE", "unrecorded"),
    }  # fmt: skip


def _contrast(
    read: dict[str, dict[str, list[Any]]], arm: str, minus: str, estimate: stats.Estimate
) -> dict[str, Any]:
    def gaps(field: str) -> list[float]:
        return [a - b for a, b in zip(read[arm][field], read[minus][field], strict=True)]

    per_seed, at_threshold = gaps("sens"), gaps("sens_val_threshold")
    boot = (100 * estimate.lo, 100 * estimate.hi)
    t = stats.paired_t_interval(per_seed)
    lo, hi = stats.conservative_interval(boot, t)
    return {
        "arm": arm,
        "minus": minus,
        "delta": float(np.mean(per_seed)),
        "lo": lo,
        "hi": hi,
        "bootstrap": list(boot),
        "t": list(t),
        "p": max(estimate.p_value, stats.paired_t_p_value(per_seed)),
        "claim": reanalysis.claim_label(lo, hi),
        "paired_sd": float(np.std(per_seed, ddof=1)),
        "seeds_with_gain": sum(gap > 0 for gap in per_seed),
        "per_seed": per_seed,
        "val_threshold": {
            "delta": float(np.mean(at_threshold)),
            "t": list(stats.paired_t_interval(at_threshold)),
        },
    }


def safe_job(job: Job, settings: Settings) -> dict[str, Any]:
    """Run one job; a failure is recorded as a result, not raised."""
    try:
        return run_job(job, settings)
    except Exception as error:  # every job counts: a failure is a result
        return {
            "key": job.key, "name": job.name, "tag": job.tag, "regime": job.regime,
            "epochs": job.epochs, "status": f"failed: {error!r}",
            "code": os.environ.get("AUCRESHAPE_CODE", "unrecorded"),
        }  # fmt: skip


def _work(job: Job, settings: Settings) -> dict[str, Any]:
    torch.set_num_threads(1)
    return safe_job(job, settings)


def run_shard(index: int, shards: int, workers: int, out: Path, settings: Settings) -> None:
    """Run one kernel's jobs, appending each to ``levels.jsonl``."""
    out.mkdir(parents=True, exist_ok=True)
    jobs = plan()[index::shards]
    context = multiprocessing.get_context("fork")
    with context.Pool(workers) as pool, (out / "levels.jsonl").open("a") as log:
        work = functools.partial(_work, settings=settings)
        for row in pool.imap_unordered(work, jobs):
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row["key"], row["status"][:80], f"{row.get('seconds', 0):.0f} s", flush=True)


# ------------------------------------------------------------------------------------ analysis


def load_rows(root: Path) -> list[dict[str, Any]]:
    """Return every row of every ``levels.jsonl`` under a folder."""
    return [
        json.loads(line)
        for path in sorted(root.rglob("levels.jsonl"))
        for line in path.read_text().splitlines()
    ]


def analyse(rows: Sequence[dict[str, Any]], lab_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Check the study, then read the predictions fixed in the design.

    Parameters
    ----------
    rows : sequence of dict
        The study's rows, from ``run_job``.
    lab_rows : sequence of dict
        The rows of the lab's extended run, whose conclusions are compared.

    Returns
    -------
    dict
        ``missing``, ``failed`` and ``duplicates`` jobs; ``lead``, six contrasts with Holm
        p-values; ``loss``; ``elsewhere``, targeting against the random control; ``speed_check``;
        ``against_lab``, one entry per lab contrast whose interval excluded 0; and ``rows``.
    """
    codes = {row["code"] for row in rows}
    if len(codes) > 1:
        raise ValueError(f"Rows come from different code: {sorted(codes)}.")
    expected = [job.key for job in plan()]
    counts = Counter(row["key"] for row in rows)
    ok = {row["key"]: row for row in rows if row["status"] == "ok"}
    found = {
        (key, c["arm"], c["minus"]): {"key": key, "regime": row["regime"], **c}
        for key, row in ok.items()
        for c in row["contrasts"]
    }

    lead = [
        found[key]
        for regime in REGIMES
        for minus in ("ce", "weighted_bce", "matched_random")
        if (key := ("|".join((*LEAD, regime, str(EPOCHS))), "aucreshape", minus)) in found
    ]
    adjusted = stats.holm([c["p"] for c in lead]) if lead else []
    lead = [
        {**c, "p_holm": float(p), "confirmed": bool(c["lo"] > 0 and p < 0.05)}
        for c, p in zip(lead, adjusted, strict=True)
    ]
    loss = found.get(("|".join((*LOSS, str(EPOCHS))), "aucreshape", "weighted_bce"))

    elsewhere = []
    for job in plan():
        if job.epochs != EPOCHS or (job.name, job.tag) == LEAD:
            continue
        if (job.name, job.tag, job.regime) == LOSS:
            continue
        suffix = "_6x" if job.regime == "paper" else ""
        c = found.get((job.key, f"aucreshape{suffix}", f"matched_random{suffix}"))
        if c is not None:
            elsewhere.append({**c, "result": _within(c["lo"], c["hi"])})

    speed = [
        {**c, "gain_remains": bool(c["lo"] > 0)}
        for regime in REGIMES
        if (c := found.get(
            ("|".join((*LEAD, regime, str(LONG_EPOCHS))), "aucreshape", "weighted_bce")
        ))
    ]  # fmt: skip

    against = []
    for old in lab_rows:
        key = f"{old['name']}|{old['tag']}|{old['regime']}|{EPOCHS}"
        for c in old.get("contrasts", []):
            new = found.get((key, "aucreshape", c["minus"]))
            if new is None or c["lo"] <= 0 <= c["hi"]:
                continue
            sign = 1 if c["lo"] > 0 else -1
            low, high = sorted((sign * new["lo"], sign * new["hi"]))
            result = "confirmed" if low > 0 else "reversed" if high < 0 else "not confirmed"
            against.append({**new, "lab": [c["delta"], c["lo"], c["hi"]], "result": result})

    return {
        "jobs": len(rows),
        "missing": [key for key in expected if key not in counts],
        "failed": sorted({row["key"] for row in rows if row["status"] != "ok"}),
        "duplicates": sorted(key for key, count in counts.items() if count > 1),
        "code": sorted(codes),
        "lead": lead,
        "loss": None if loss is None else {**loss, "confirmed": bool(loss["hi"] < 0)},
        "elsewhere": elsewhere,
        "speed_check": speed,
        "against_lab": against,
        "rows": [ok[key] for key in expected if key in ok],
    }


def _within(lo: float, hi: float) -> str:
    if lo >= -1 and hi <= 1:
        return "within 1 point"
    return "outside 1 point" if lo > 1 or hi < -1 else "inconclusive"


def _points(c: dict[str, Any]) -> str:
    return f"{c['delta']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]"


def markdown(report: dict[str, Any]) -> str:
    """Return the report as Markdown tables, differences in points."""
    lines = [
        "Synthetic confirmation (S13e, study 2). Sensitivity at 98% specificity, in points.",
        "",
        f"Jobs: {report['jobs']}; missing: {report['missing'] or 'none'}; "
        f"failed: {report['failed'] or 'none'}; duplicates: {report['duplicates'] or 'none'}; "
        f"code: {report['code']}.",
        "",
        "## Prediction 1: the lead",
        "",
        "| Regime | Minus | Difference | Holm p | Confirmed |",
        "|---|---|---|---|---|",
        *(
            f"| {c['regime']} | {c['minus']} | {_points(c)} | {c['p_holm']:.4f} "
            f"| {'yes' if c['confirmed'] else 'no'} |"
            for c in report["lead"]
        ),
        "",
        "## Prediction 2: the loss",
        "",
    ]
    if report["loss"] is not None:
        verdict = "confirmed" if report["loss"]["confirmed"] else "not confirmed"
        lines += [f"{_points(report['loss'])} against weighted BCE: {verdict}.", ""]
    lines += [
        "## Prediction 3: elsewhere, AUCReshaping minus its matched random control",
        "",
        "| Job | Arm | Difference | Result |",
        "|---|---|---|---|",
        *(
            f"| {c['key'].replace('|', ', ')} | {c['arm']} | {_points(c)} | {c['result']} |"
            for c in report["elsewhere"]
        ),
        "",
        "## Speed check: 60 epochs, against weighted BCE",
        "",
        *(
            f"- {c['regime']}: {_points(c)}, gain remains: {'yes' if c['gain_remains'] else 'no'}"
            for c in report["speed_check"]
        ),
        "",
        "## The lab's conclusions, one by one",
        "",
        "| Job | Minus | Lab | New | Result |",
        "|---|---|---|---|---|",
        *(
            f"| {c['key'].replace('|', ', ')} | {c['minus']} "
            f"| {c['lab'][0]:+.2f} [{c['lab'][1]:+.2f}, {c['lab'][2]:+.2f}] | {_points(c)} "
            f"| {c['result']} |"
            for c in report["against_lab"]
        ),
        "",
        "## Every contrast",
        "",
        "| Job | Arm | Minus | Arm's sensitivity | Difference | Wording "
        "| At the validation threshold (paired t) |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in report["rows"]:
        for c in row["contrasts"]:
            at = c["val_threshold"]
            sens = np.mean(row["arms"][c["arm"]]["sens"])
            lines.append(
                f"| {row['key'].replace('|', ', ')} | {c['arm']} | {c['minus']} | {sens:.1f} "
                f"| {_points(c)} | {c['claim']} "
                f"| {at['delta']:+.2f} [{at['t'][0]:+.2f}, {at['t'][1]:+.2f}] |"
            )
    lines += [
        "",
        "## Realised specificity at the validation threshold, 98 requested",
        "",
        "| Job | Arm | Sensitivity | Specificity |",
        "|---|---|---|---|",
    ]
    for row in report["rows"]:
        for arm, values in row["arms"].items():
            lines.append(
                f"| {row['key'].replace('|', ', ')} | {arm} "
                f"| {np.mean(values['sens_val_threshold']):.1f} "
                f"| {np.mean(values['realised_specificity']):.2f} |"
            )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------- kernels

KERNEL = """# A private, offline CPU kernel. The code comes from the attached bundle.
import hashlib, os, subprocess, sys
from pathlib import Path

found = sorted(Path("/kaggle/input").rglob("src/aucreshape/__init__.py"))
bundle = found[0].parents[2]
code = hashlib.sha256((bundle / "code_manifest.txt").read_bytes()).hexdigest()
env = dict(
    os.environ, PYTHONPATH=f"{{bundle / 'src'}}:{{bundle}}", AUCRESHAPE_CODE=code,
    OMP_NUM_THREADS="1",
)
subprocess.run(
    [sys.executable, "-m", "benchmarks.review.synthetic_confirm", *{args}], env=env, check=True
)
"""


def make_kernel(root: Path, user: str, index: int, shards: int, *, smoke: bool = False) -> Path:
    """Write one private, offline CPU kernel; return its folder."""
    slug = "aucreshape-s13e-synth-smoke" if smoke else f"aucreshape-s13e-synth-{index}"
    folder = root / slug
    folder.mkdir(parents=True, exist_ok=True)
    args = ["worker", "--index", str(index), "--shards", str(shards)]
    if smoke:
        args.append("--smoke")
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
        "dataset_sources": [f"{user}/{BUNDLE_SLUG}"],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return folder


def main() -> None:
    """Write the bundle or the kernels, run one worker in a kernel, or analyse the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    user = os.environ.get("KAGGLE_USER", "KAGGLE_USER")
    bundle = commands.add_parser("bundle")
    bundle.add_argument("--user", default=user)
    bundle.add_argument("--out", type=Path, required=True)
    make = commands.add_parser("make")
    make.add_argument("--user", default=user)
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--shards", type=int, default=2)
    make.add_argument("--smoke", action="store_true")
    worker = commands.add_parser("worker")
    worker.add_argument("--index", type=int, required=True)
    worker.add_argument("--shards", type=int, required=True)
    worker.add_argument("--workers", type=int, default=4)
    worker.add_argument("--smoke", action="store_true")
    read = commands.add_parser("analyse")
    read.add_argument("--root", type=Path, required=True)
    read.add_argument("--lab", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "bundle":
        print(xray.make_bundle(Path(__file__).parents[2], args.out, args.user, BUNDLE_SLUG))
    elif args.command == "make":
        shards = 1 if args.smoke else args.shards
        for index in range(shards):
            print(make_kernel(args.out, args.user, index, shards, smoke=args.smoke))
    elif args.command == "worker":
        settings = smoke_settings() if args.smoke else Settings()
        out = Path("/kaggle/working/results")
        run_shard(args.index, args.shards, args.workers, out, settings)
    else:
        report = analyse(load_rows(args.root), load_rows(args.lab))
        (args.root / "report.json").write_text(json.dumps(report, indent=1) + "\n")
        (args.root / "report.md").write_text(markdown(report))
        print(args.root / "report.md")


if __name__ == "__main__":
    main()
