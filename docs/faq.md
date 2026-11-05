# FAQ

## Should I use AUCReshaping?

A tuned `pos_weight` is a reasonable first step. On NIH chest X-rays, our evaluation showed no advantage of
AUCReshaping over a tuned class weight. In simulations it beat a tuned class weight in 3 of 28 situations: by about two
points with a small linear model trained on 2,000 samples, in both directions, and by about half a point in one
setting with 50 positives. If you try it, compare it with a tuned class weight on your own validation data. The
[Results](results.md) page has the details.

## Why did my validation loss not change after switching to `AUCReshapingLoss`?

Outside training (`criterion.eval()` or `torch.no_grad()`), the loss equals plain BCE, so it stays
comparable with your baseline. Checkpoints are better selected on `metrics.sensitivity_at_specificity`.

## Why does `last_stats["boosted_fraction"]` stay at 0?

The tracker is probably not ready yet. It needs about `10 / (1 - s)` negatives before it boosts, which
`criterion.tracker.ready` and `criterion.tracker.support` show. With rare negatives,
`ThresholdTracker.from_scores` on a validation pass or `strategy="epoch"` can help. Boosting also waits
until `warmup_steps` have passed.

## Which class is "positive"?

The positive class is the one whose sensitivity you want to raise. See
[Label conventions](concepts/label-conventions.md).

## Does it work with gradient accumulation or several heads?

Yes. The tracker is updated on every training call, so once per micro-batch. Each head needs its own
criterion, because calling one criterion twice per step feeds both batches to its tracker.

## Does it work with AMP, `torch.compile`, DDP or FSDP?

AMP, `torch.compile` and DDP are tested. FSDP works when all ranks are in the default process group, since
the tracker has no `process_group` argument.

## Can I use it for multi-class (softmax) models?

Not directly. To reshape one class, pass that class's one-vs-rest logit
`logits[:, k] - torch.logsumexp(other_logits, dim=1)` as a binary logit.

## How does it compare with LibAUC, focal loss or weighted BCE?

LibAUC optimises AUC or partial AUC with pairwise surrogate losses. Focal loss and weighted BCE re-weight
samples across the whole score range. AUCReshaping keeps BCE and re-weights the positives misclassified at
your operating point. The [Results](results.md) page compares it with plain training and a tuned class
weight.

## Is this the authors' code?

No. It is an independent implementation written from the paper, and it is not affiliated with the authors
or with Siemens Healthineers.
