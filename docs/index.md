# aucreshape

`aucreshape` is a PyTorch implementation of
[AUCReshaping](https://doi.org/10.1038/s41598-023-48482-x) (Bhat et al., *Scientific Reports* 13, 21097,
2023), with an evaluation of the method. During fine-tuning, AUCReshaping raises the loss of the positives
that a classifier misses at a high-specificity threshold, such as the 95th or 98th percentile of the
negatives' scores. The aim is a higher sensitivity at that operating point.

```python
from aucreshape import AUCReshapingLoss

criterion = AUCReshapingLoss(target_specificity=0.95, boost=0.2)  # was nn.BCEWithLogitsLoss()
loss = criterion(logits, targets)
```

The loss is called like `BCEWithLogitsLoss`, with the same `reduction`, `pos_weight` and `weight`
arguments, and it equals BCE outside training. It accepts binary and multi-label `(N, C)` logits with
masks for missing labels. It works with any model and data loader, on CPU and CUDA, with mixed precision,
`torch.compile`, DDP, checkpoints, Lightning and Hugging Face. The loss and its gradients stay finite for
every finite logit.

The library is complete and tested. [Getting started](getting-started.md) explains how to install it from
GitHub, since it is not published on PyPI.

## Results in brief

On NIH chest X-rays, no advantage of AUCReshaping over plain training or a tuned class weight was shown. The
mean differences were below half a point of sensitivity, and the intervals reach about two points on either side. On the
credit-card data used in the paper, fine-tuning with AUCReshaping gave results close to continued
training. In simulations, it beat a tuned class weight in 3 of 28 situations, most clearly with a small linear
model trained on 2,000 samples. A test shows that the library trains to the same weights as a literal reading of the
paper's recipe. These results suggest tuning a class weight first and comparing AUCReshaping against it. The
[Results](results.md) page gives the numbers, the limits and a guide on when to use the method.

!!! tip "The label convention"
    Label 1 is the class whose sensitivity you want to raise, and label 0 is the class whose specificity
    you hold fixed. See [Label conventions](concepts/label-conventions.md).

!!! warning "A fine-tuning method"
    AUCReshaping is defined for fine-tuning, so it is applied after training with BCE. See
    [the method](concepts/method.md#when-it-helps).
