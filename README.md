# aucreshape

[![CI](https://github.com/ibouftini/AUCReshaping/actions/workflows/ci.yml/badge.svg)](https://github.com/ibouftini/AUCReshaping/actions/workflows/ci.yml)
[![Docs](https://github.com/ibouftini/AUCReshaping/actions/workflows/docs.yml/badge.svg)](https://ibouftini.github.io/AUCReshaping/)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)](https://github.com/ibouftini/AUCReshaping)
[![License MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

`aucreshape` is a PyTorch implementation of
[AUCReshaping](https://doi.org/10.1038/s41598-023-48482-x) (Bhat et al., *Scientific Reports* 2023).
During fine-tuning, the method raises the loss of the positives that a classifier misses at a
high-specificity threshold, such as 95% or 98% specificity. The aim is a higher sensitivity at that
operating point.

The loss replaces `nn.BCEWithLogitsLoss` in an existing training loop. It accepts binary and multi-label
outputs and works with any model and data loader, on CPU or GPU, with mixed precision, distributed
training, checkpoints, Lightning and Hugging Face.

The library is complete and tested. It is installed from GitHub and is not published on PyPI.

## Results in brief

We compared AUCReshaping with plain training, a tuned class weight and random controls on NIH chest X-rays
(10 seeds), on the credit-card data used in the paper (10 data splits) and in simulations (28 situations,
20 seeds).
The chest X-ray study followed a [protocol](benchmarks/PROTOCOL.md) that was published before its results
were decoded.

On NIH chest X-rays, no advantage of AUCReshaping over plain training or a tuned class weight was shown. The
mean differences were below half a point of sensitivity, and the intervals reach about two points on either side. On the
credit-card data, fine-tuning with AUCReshaping gave results close to continued training. In the
simulations, AUCReshaping beat a tuned class weight in 3 of 28 situations, most clearly with a small linear model
trained on 2,000 samples. A
stronger boost often lowered sensitivity. These results suggest tuning a class weight first,
with AUCReshaping as an option to compare against it. The figures, the limits of the study
and a guide on when to use the method are on the
[Results page](https://ibouftini.github.io/AUCReshaping/results/).

## Install

```bash
pip install "aucreshape @ git+https://github.com/ibouftini/AUCReshaping"              # needs only torch >= 2.1
pip install "aucreshape[lightning] @ git+https://github.com/ibouftini/AUCReshaping"   # optional Lightning callback
```

From a clone, `pip install .` installs the package (add `-e` for an editable install).

## Quickstart

```python
import torch
from aucreshape import AUCReshapingLoss, metrics

x = torch.randn(4096, 10)
y = (x[:, 0] + x[:, 1] ** 2 + torch.randn(4096) > 2.5).float()  # imbalanced labels
model = torch.nn.Sequential(torch.nn.Linear(10, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
criterion = AUCReshapingLoss(0.95, boost=0.2, warmup_steps=150)  # was BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
for step in range(200):
    loss = criterion(model(x).squeeze(-1), y)  # label 1 = the class to detect
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
print(metrics.sensitivity_at_specificity(model(x).squeeze(-1).detach(), y, 0.95))
```

The first 150 steps use plain BCE (`warmup_steps`) and the last 50 fine-tune with AUCReshaping. The method
is defined for fine-tuning, so a model should first be trained with BCE.

## How it works

1. A threshold tracker estimates the logit $\theta$ at which the negatives (label 0) reach the target
   specificity, from recent training batches. At 95% specificity this is about the 95th percentile of
   their logits.
2. Positives with a logit below $\theta$ would be missed at that operating point, and their loss is
   increased. The paper's Eq. 1 replaces $-\log p$ with $-\log(p - b)$. A detached floor keeps the loss
   defined, and the gradient non-zero, when $p \le b$.
3. Every other sample keeps the BCE loss. Outside training (`eval()` or `no_grad()`) the loss equals BCE,
   so validation losses can be compared with a BCE baseline.
4. Several specificities can carry different boosts, combined by `band`, `sum` or `max`. The boost can
   act on the probability as in the paper (`prob`), on the logit, or as a loss weight.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/how-it-works-dark.svg">
  <img alt="Logit distributions of negatives and positives. The threshold theta leaves 95% of the negatives below it; the positives below theta are missed at 95% specificity and their loss is boosted, the positives above theta keep plain BCE." src="docs/figures/how-it-works.svg">
</picture>

## The label convention

Label 1 is the class whose sensitivity you want to raise, and label 0 is the class whose specificity you
hold fixed. With disease labelled 1, the loss can be used as it is. The paper boosts the normal class, for
example to pass as many normal transactions as possible while flagging 99% of fraud. With fraud labelled 1,
this corresponds to `criterion(-logits, 1 - targets)`.

## Common mistakes

- `model.eval()` does not switch the criterion. Validation should run under `torch.no_grad()`, or between
  `criterion.eval()` and `criterion.train()`. Otherwise validation batches update the threshold tracker,
  and the loss warns when it detects this.
- Validation BCE usually rises while sensitivity at the operating point improves. Checkpoints are better
  selected on `metrics.sensitivity_at_specificity(val_logits, val_targets, s)` than on validation loss.
- A script that trains from scratch can keep its BCE epochs as a warm-up
  (`warmup_steps = bce_epochs * len(train_loader)`, counted in micro-batches). One to three fine-tuning
  epochs at 0.1 to 0.3 times the learning rate can follow, with the best epoch chosen on validation
  sensitivity.
- A model with a validation AUC near 0.5 needs fixing first, because no loss can reshape a ROC curve that
  does not separate the classes.
- `criterion.last_stats` describes the last batch. Per-epoch logs need an average over batches.

## Choosing hyperparameters

- `target_specificity` is the operating point you deploy at.
- `boost` in the default `prob` mode usually lies between 0.1 and 0.4. Three or four values can be
  compared on validation sensitivity at the target specificity.
- `min_ratio` sets the floor used when $p \le b$, and with it most of the strength of the boost. It is
  worth tuning together with `boost`.
- The tracker needs about `10 / (1 - s)` negatives before it boosts (200 at 0.95, 500 at 0.98), and warns
  when it does not get them. With rare negatives, thresholds can come from a validation pass
  (`ThresholdTracker.from_scores`).

## Features

| Area | What is available |
|---|---|
| Drop-in | `criterion(logits, targets)`, `reduction`, `pos_weight` and `weight`, with plain BCE at a boost of 0 |
| Shapes | `(N,)`, `(N, 1)` and multi-label `(N, C)` logits, and `mask=` for missing labels |
| Thresholds | `ThresholdTracker` strategies `window` (default), `batch`, `ema`, `epoch` and `fixed`, and `from_scores` or `calibrate` for validation thresholds |
| Composable | `reshaping_weights(...)` for any per-sample loss, such as focal loss or label smoothing |
| Numerics | finite loss and gradients for every finite logit, no host synchronisation in the forward pass, AMP and `torch.compile` |
| Engineering | correct under DDP (all-gather), checkpoints through `state_dict`, a Lightning callback and a Hugging Face `Trainer` recipe |
| Metrics | `threshold_at_specificity`, `sensitivity_at_specificity`, `sensitivity_at_threshold` and `partial_auc`, tested against scikit-learn |

The [`examples/`](examples/) folder has one script per integration, and CI runs each of them. The full
documentation is at [ibouftini.github.io/AUCReshaping](https://ibouftini.github.io/AUCReshaping/).

## How it compares

| Method | How it changes the loss | Targets the operating point | Extra state |
|---|---|---|---|
| Weighted BCE (`pos_weight`) | re-weights all positives | no | none |
| Focal loss | re-weights hard examples everywhere | no | none |
| LibAUC partial-AUC losses | replaces BCE with a pairwise AUC surrogate | a range of false-positive rates | per-sample buffers and dedicated samplers |
| AUCReshaping | boosts the positives missed at the threshold | yes | a small threshold tracker |

## Citation

If you use this software, please cite the paper, and this repository through `CITATION.cff`.

```bibtex
@article{bhat2023aucreshaping,
  title   = {AUCReshaping: improved sensitivity at high-specificity},
  author  = {Bhat, Sheethal and Mansoor, Awais and Georgescu, Bogdan and Panambur, Adarsh B.
             and Ghesu, Florin C. and Islam, Saahil and Packh{\"a}user, Kai
             and Rodr{\'i}guez-Salas, Dalia and Grbic, Sasa and Maier, Andreas},
  journal = {Scientific Reports},
  volume  = {13},
  pages   = {21097},
  year    = {2023},
  doi     = {10.1038/s41598-023-48482-x}
}
```

This implementation was written independently from the paper. It is not affiliated with the authors or
with Siemens Healthineers.

## Development

```bash
uv sync --all-groups
uv run ruff format . && uv run ruff check . && uv run mypy src
uv run pytest
```

CI fails if the test coverage of `src/` falls below 90%.
