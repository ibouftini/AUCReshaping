"""The library trains like a plain, literal reading of the paper.

The reference below follows the paper step by step (Fig. 3 and Eq. 1, pp. 4-5; p. 8), in plain
loops and without any library code: at each iteration, take the thresholds at the target
specificities from recent training scores, find the positives below them, and subtract the boost
inside the logarithm. It shares two choices with the library, which the paper leaves open and
``docs/concepts/implementation-vs-paper.md`` lists: the floor for p - b <= 0, and the window of
scores.
"""

import math

import pytest
import torch
from torch import nn

from aucreshape import AUCReshapingLoss

SPECS = [0.90, 0.92, 0.95, 0.98]  # the paper's thresholds and boosts (p. 8)
BOOSTS = [0.4, 0.2, 0.1, 0.1]
FLOOR = 0.1
STEPS, BATCH = 60, 64


def _data():
    g = torch.Generator().manual_seed(0)
    y = (torch.rand(STEPS * BATCH, generator=g) < 0.5).double()
    x = torch.randn(STEPS * BATCH, 6, generator=g, dtype=torch.float64) + 0.6 * y[:, None]
    return x, y


def _model():
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 1)).double()


def _threshold(scores, specificity):
    """Return the score that a share ``specificity`` of the negatives does not exceed."""
    ordered = sorted(scores)
    position = specificity * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (position - low) * (ordered[high] - ordered[low])


def _literal_loss(z, y, thresholds, pos_weight):
    """Eq. 1, one sample at a time, averaged over the batch."""
    terms = []
    for logit, label in zip(z, y, strict=True):
        p = torch.sigmoid(logit)
        b = 0.0
        if label == 1 and thresholds is not None:
            for theta, boost in zip(thresholds, BOOSTS, strict=True):
                if (
                    float(logit.detach()) < theta
                ):  # misclassified at this threshold: the lowest one decides
                    b = boost
                    break
        if label == 1:
            b = min(b, (1 - FLOOR) * float(p.detach()))  # Eq. 1 is undefined for p <= b
            terms.append(-pos_weight * torch.log(p - b))
        else:
            terms.append(-torch.log(1 - p))
    return torch.stack(terms).mean()


def _train(step_loss, batch_order=range(STEPS)):
    x, y = _data()
    model = _model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    losses = []
    for i in batch_order:
        rows = slice(i * BATCH, (i + 1) * BATCH)
        loss = step_loss(model(x[rows]).squeeze(-1), y[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses, torch.cat([p.detach().flatten() for p in model.parameters()])


@pytest.mark.parametrize("window", [200, 100_000])
@pytest.mark.parametrize("pos_weight", [1.0, 5.0])
def test_training_matches_a_literal_reading_of_the_paper(window, pos_weight):
    negatives, boosted = [], []

    def literal(z, y):
        ready = len(negatives) >= 100
        thresholds = [_threshold(negatives[-window:], s) for s in SPECS] if ready else None
        if ready:
            boosted.append(float(((z < thresholds[-1]) & (y == 1)).double().sum()))
        loss = _literal_loss(z, y, thresholds, pos_weight)
        negatives.extend(z[y == 0].tolist())
        return loss

    criterion = AUCReshapingLoss(
        SPECS, boost=BOOSTS, min_ratio=FLOOR, pos_weight=pos_weight, window_size=window,
        min_negatives=100,
    )  # fmt: skip
    expected, reference = _train(literal)
    actual, ours = _train(criterion)
    assert sum(boosted) > 500  # the boost really acts
    assert actual == pytest.approx(expected, rel=1e-5)
    torch.testing.assert_close(ours, reference, rtol=1e-4, atol=1e-5)

    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float64))
    _, plain = _train(bce)
    assert (ours - plain).abs().max() > 0.1  # and changes the model far beyond that tolerance
