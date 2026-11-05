# Label conventions

!!! tip "The rule"
    Label 1 is the class whose sensitivity you want to raise. Label 0 is the class whose
    specificity you hold fixed.

The thresholds come from the label-0 scores, as a quantile at the target specificity. The label-1
samples below them are boosted.

## Medical convention (disease = 1)

A typical goal is to detect disease with at most 2% false alarms on healthy cases. The loss is then
used as it is.

```python
criterion = AUCReshapingLoss(0.98, boost=0.2)
loss = criterion(logits, disease_labels)
```

## The paper's convention (normal = 1)

The paper calls the normal class positive and measures specificity on the abnormal one. A triage
system, for example, clears as many normal chest X-rays as possible while missing at most 2% of
abnormal ones. A fraud system passes as many normal transactions as possible while flagging at least
99% of fraud. With labels `abnormal = 1`, the logits are negated and the labels flipped.

```python
loss = criterion(-logits, 1 - labels)  # normal is now positive, abnormal is the reference
```

The quantities the criterion reports then refer to the flipped space.

- a threshold $\theta$ on `-logits` is the threshold $-\theta$ on `logits`, with "below" and "above"
  swapped;
- `pos_weight` weights the normal class;
- metrics need the same flip, as in `metrics.sensitivity_at_specificity(-logits, 1 - labels, 0.99)`.

A property test checks that the flipped tracker thresholds the abnormal scores and boosts
exactly the normal samples a fraud-catching threshold would flag.
