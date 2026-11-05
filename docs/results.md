# Results

!!! abstract "Summary"
    A test trains the library next to a literal reading of the paper's recipe, and both end with the same
    weights. On NIH chest X-rays, the main study, no advantage of AUCReshaping over plain training or a
    tuned class weight was shown. The mean differences were below half a point of sensitivity, and the 95%
    intervals reach up to about two points on either side, so the study is inconclusive at the one-point
    level. On the credit-card data used in the paper, fine-tuning with AUCReshaping gave results close to
    continued training. In simulations, AUCReshaping beat a tuned class weight in 3 of 28 situations, and a
    stronger boost often lowered sensitivity. These results suggest tuning a class weight first and
    comparing AUCReshaping against it.

Every number below is a sensitivity at a fixed high specificity, in percentage points, with a 95% interval.
The chest X-ray study followed a [protocol](https://github.com/ibouftini/AUCReshaping/blob/main/benchmarks/PROTOCOL.md)
whose rules for reading the results were published before the results were decoded (releases
[`protocol-v1`](https://github.com/ibouftini/AUCReshaping/releases/tag/protocol-v1) and
[`protocol-v1.1`](https://github.com/ibouftini/AUCReshaping/releases/tag/protocol-v1.1)). The full reports
behind this page are in
[`benchmarks/reports/`](https://github.com/ibouftini/AUCReshaping/tree/main/benchmarks/reports), and the
code is in [`benchmarks/`](https://github.com/ibouftini/AUCReshaping/tree/main/benchmarks).

## Agreement with the paper

The test `test_training_matches_a_literal_reading_of_the_paper` implements the recipe of the paper in plain
loops. At every iteration it takes the thresholds from recent training scores, finds the positives below
them and applies Eq. 1. It trains the same small network with that version and with the library. The
weights match, with and without class weights. The reference shares two choices with the library, the
floor used where Eq. 1 is undefined and the window of training scores, because the paper does not define
them.

Unit tests check the loss against Eq. 1, the thresholds at a given specificity and the metrics against
scikit-learn. An independent review of the code found the loss, thresholds, metrics and statistics
correct, and a second review examined the design of the chest X-ray study before it ran.

The page [The implementation and the paper](concepts/implementation-vs-paper.md) lists each choice the paper
leaves open. The floor used where $p \le b$ sets most of the strength of the boost. The chest X-ray study
tuned it on validation data, the simulations used the settings tuned in earlier runs, and the credit-card
study kept the library's default.

## Chest X-rays

The task is pleural effusion on [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC). The official
test list has 25,596 images, about 4,650 of them with effusion, so about 93 effusion images set the 98%
threshold. As in the paper, the boosted class is the images without effusion, and specificity is measured
on the images with effusion. Each method fine-tunes the same DenseNet-121 from
[TorchXRayVision](https://github.com/mlmed/torchxrayvision), which was trained on PadChest and did not see
these images. The optimizer, learning rate, 10 epochs, augmentation and data order are the same for every
method, with 10 seeds each. Settings were tuned on validation data only, with the same five strengths
for AUCReshaping and for the class weight. Intervals resample patients and seeds.

| AUCReshaping compared with | AUCReshaping | Other method | Difference [95% interval] |
|---|---|---|---|
| Plain training with class-ratio weights (CE) | 25.5 | 25.9 | -0.4 [-1.3, +0.5] |
| A tuned class weight | 25.5 | 25.6 | -0.1 [-1.6, +1.1] |
| A random control at about 6x | 25.3 | 25.9 | -0.5 [-1.9, +0.8] |

![Every seed of the three comparisons](figures/final/chest-xray-seeds.svg#only-light)
![Every seed of the three comparisons](figures/final/chest-xray-seeds-dark.svg#only-dark)

The first two rows use the tuned AUCReshaping, for which validation data preferred a gentle setting of
about 1.3 times the plain gradient. The tuned class weight was about 3 times. The third row compares
AUCReshaping at about 6 times with a control that gives extra weight to randomly chosen images without
effusion. This control tests whether the choice of images matters, and it received about 13% more extra
gradient than AUCReshaping.

Each interval includes zero and extends past one point on at least one side. In the protocol's wording,
each comparison is inconclusive, and no advantage of AUCReshaping was shown. All six methods ended between
25.3% and 26.3%, which is about the spread between two seeds of plain training (median 0.9 points). Half
to two thirds of the images without effusion were boosted at every epoch, so the boost remained active
throughout training. The baseline AUC of 0.807 lies within the range of published effusion results on
this test list (0.76 to 0.83).

Two readings were planned as sensitivity analyses. When the epoch is chosen by the lowest validation loss,
the rule used in the paper, AUCReshaping at about 6x was 2.0 points [-3.5, -0.5] below its random control
and also below CE and the class weight. At the threshold set on validation data, the compared methods
differ by less than 0.3 points.

A threshold set for 98% specificity on validation data gave about 99.3% specificity on the test set, and
therefore about 14% sensitivity where the test ROC gives about 26%. This happened with every method, so it
is worth checking the specificity a deployed threshold really gives.

## Credit card

The [credit-card fraud data](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) was split with the
paper's sizes on 10 random splits. Each split trains the paper's baseline, an MLP with SGD for 200 epochs
and a weight of 5 on normal transactions. From that model, each method fine-tunes for 20 more epochs with
the same data order. As in the paper, normal transactions are the boosted class, with the paper's boosts of
0.2 at specificities 0.90 to 0.99.

| Specificity on fraud | Continued training | AUCReshaping | Difference [95% interval] |
|---|---|---|---|
| 98% | 60.2 | 60.4 | +0.2 [-0.6, +1.0] |
| 99% | 45.4 | 44.6 | -0.8 [-1.7, +0.2] |
| 99.99% | 27.6 | 26.9 | -0.7 [-2.2, +0.8] |

The same extra weight given to randomly chosen normal transactions gave slightly higher values than
AUCReshaping (-0.5 [-1.5, +0.5] at 98% specificity), so no effect of choosing the missed transactions was
shown. Summing the boosts across thresholds, a stronger variant, lowered sensitivity at 99.99% specificity
by 6.3 points [-11.7, -0.9]. This study had no tuned class weight.

The paper reports relative gains of 3.05% at 99% specificity and 27.4% at 99.99% specificity on this
dataset, from baselines of 0.73 and 0.33 (Table 7, whose header gives 98% for the first value). These
gains were not observed in our setup. About two frauds set each split's 98% threshold, and the
sensitivity of the baseline had a standard deviation of about 20 points across splits.

## Simulations

The simulations cover 14 situations in two directions, boosting the rare class or the common class as in
the paper. They vary the size of the model, the amount of data, the number of positives and the change of
the data after training. Each situation has 20 seeds and 100,000 test samples. Every method fine-tunes the
same pretrained model per seed, with settings fixed before the runs.

Number of situations, out of 14, where the interval shows AUCReshaping above the other method, within one
point of it, or below it:

| Direction | Compared with | Above | Within 1 point | Below |
|---|---|---|---|---|
| Rare class boosted | Plain training | 7 | 7 | 0 |
| Rare class boosted | A tuned class weight | 1 | 10 | 3 |
| Rare class boosted | A random control | 1 | 11 | 2 |
| Common class boosted | Plain training | 1 | 12 | 1 |
| Common class boosted | A tuned class weight | 2 | 11 | 1 |
| Common class boosted | A random control | 1 | 13 | 0 |
| Common class boosted, about 6x | Plain training | 1 | 5 | 7 |

The last row has one inconclusive situation. Where boosting the rare class helped, a tuned class weight or
a random control usually helped as much, which suggests that the gain came mainly from the extra weight on
the class.

AUCReshaping beat a tuned class weight by about two points with a linear model trained on 2,000 samples, in
both directions (+2.1 [+1.1, +3.1] and +2.0 [+0.7, +3.3]). The setting chosen there is the strongest in the
grid, and about 98% of its extra gradient comes from the floor, so this gain reflects our choice for
$p \le b$ more than Eq. 1 itself. With 60 fine-tuning epochs, the gain grew with the common class boosted
(+3.8 [+2.0, +5.6]) and was no longer shown with the rare class boosted (+0.2 [-1.0, +1.4], inconclusive).
The third gain was smaller: +0.5 [+0.1, +1.1] with 50 training positives at a prevalence of 2%, with the
common class boosted, so its size is uncertain.

AUCReshaping did worse than a tuned class weight with a larger network (two layers of 256) on 2,000
samples, by 3.1 points [-4.0, -2.2]. It also did worse in three situations with few positives or a low
prevalence, by 0.5 to 1.7 points.

## When to use it

| Situation | Suggestion |
|---|---|
| No class weight tuned yet | Tune one first. It is a single number, and in our simulations it matched or beat AUCReshaping in 25 of 28 situations |
| A small model, little data and one operating point of interest | AUCReshaping may be worth comparing with a tuned class weight, with `min_ratio` tuned as well |
| A large network on little data, or few positives | Our simulations suggest caution, since AUCReshaping did worse there |
| A large pretrained model fine-tuned on plenty of data | On chest X-rays, no advantage over plain training was shown |
| A model trained from scratch | The method is defined for fine-tuning a trained model |

For a comparison on your own data, these steps follow from our results:

- start from a trained model;
- include a tuned class weight;
- tune `min_ratio` with the boost, and expect strong boosts to lower sensitivity, as 15 times the plain
  gradient did by about 7 points on chest X-ray validation data;
- use several seeds, since single runs differ by about one point;
- check the specificity reached at a threshold set on validation data.

## Limits

- The real-image results come from one dataset, one finding and one set of starting weights. The labels
  are mined from radiology reports, so some are wrong.
- An earlier study of this library had used the same chest X-ray test list before the protocol was written.
- The chest X-ray study used no weighted sampler and a threshold window of about half an epoch. A sampler
  would shorten that window, and the effect of both choices on AUCReshaping was not tested.
- The paper averages its top five models, while our results average every run. Averaging every run would
  be expected to give smaller gains.
- On credit card, our baseline reached 60% at 98% specificity where the paper reports 73%, and the length
  of fine-tuning (20 epochs) is our choice.
- The simulated situations were chosen after earlier exploratory runs, and they are not medical data.
- The paper's main chest X-ray data is private, and the authors' code is not public.

The protocol (section 2 and section 12) describes these points and the remaining differences from the
paper.

## Reproducing the results

The data and the starting weights are public. The commands are in the
[protocol](https://github.com/ibouftini/AUCReshaping/blob/main/benchmarks/PROTOCOL.md) (section 15) and in
[`benchmarks/README.md`](https://github.com/ibouftini/AUCReshaping/blob/main/benchmarks/README.md). The
chest X-ray runs used about 39 GPU hours on Kaggle, and the pilot and tuning about 20 more. The other two
studies run on CPU.
