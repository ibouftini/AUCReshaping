# The method

## The problem

A single AUC value says little about how a model performs at the threshold where it is deployed.
Screening, fraud detection and defect detection usually run at a fixed high specificity, which keeps false
alarms on the reference class rare. The quantity of interest is the sensitivity at that point. This is one
narrow region of the ROC curve, while standard losses weigh the whole curve.

## The algorithm (paper, Eq. 1)

During fine-tuning, at every iteration:

1. find the threshold $\theta$ at which the negatives reach the target specificity (e.g. 0.98);
2. find the positives with predicted probability $p_i < \theta$ (the false negatives at that
   operating point);
3. boost their loss:

$$
\ell_i = -\big[\,y_i \log(p_i - b_i) + (1-y_i)\log(1-p_i)\big],\qquad
b_i = \begin{cases} n & y_i = 1 \text{ and } p_i < \theta \\ 0 & \text{otherwise}\end{cases}
$$

Because $-\log(p - n) > -\log p$, the boosted positives get a larger loss and a larger
gradient. The other samples keep the binary cross-entropy.

Several thresholds can carry different boosts. In the paper's example, the boosts
`[0.4, 0.2, 0.1, 0.1]` apply at specificities `[0.90, 0.92, 0.95, 0.98]`, so a positive far below the
operating point receives a larger boost than one just below it. See
[Thresholds and boosts](thresholds-and-boosts.md).

## What this library adds to the paper

| Paper | `aucreshape` |
|---|---|
| Eq. 1 is undefined when $p \le b$ (the paper itself uses boosts up to 1.0) | a detached floor keeps it finite and the gradient alive ([Numerics](numerics.md)) |
| "threshold in each iteration" from the training ROC | a `ThresholdTracker` with five strategies, warm-up, DDP all-gather and checkpointing |
| boosts on "loss values or output logits" | `mode="prob"` (Eq. 1), `"logit"` (a margin), `"weight"` (a loss weight) |
| "discrete or continuous" boosts | `band`/`sum`/`max` combination, or a schedule of the distance below $\theta$ (`linear_ramp`) |
| multi-label: each label independently | `(N, C)` logits with per-label thresholds and boosts, and masks for missing labels |

With `mode="prob"`, one threshold and a boost below the floor, the loss equals Eq. 1
exactly; a test checks this.

## When it helps

The results of our evaluation are on the [Results](../results.md) page. In summary:

- On NIH chest X-rays, no advantage over plain training or a tuned class weight was shown, with
  intervals reaching about two points on either side. On the paper's credit-card data, fine-tuning with
  AUCReshaping gave results close to continued training.
- In simulations, most of its gains were also obtained with a tuned class weight or with the same boost
  given to random samples. This suggests that these gains came mainly from the extra weight on the boosted
  class. It gained about two points over a tuned class weight with a small linear model trained on 2,000
  samples, a gain that comes mostly from our floor for $p \le b$. With the rare class boosted and a larger
  network trained on the same amount of data, it lost about three points. A stronger boost of about 6x
  lowered sensitivity in half of the situations that boost the common class.
- The method is defined for fine-tuning, so it is applied to a trained model, or after `warmup_steps`.
- When the reference class is very small, for example around 100 frauds or malignant cases in a test set,
  one or two samples decide the sensitivity at 98-99% specificity. Differences between losses are then
  hard to measure.
