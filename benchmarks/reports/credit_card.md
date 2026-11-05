# Credit card, fine-tuning with AUCReshaping (epoch 20)

Secondary study 1. Descriptive: a replication, not a primary claim, and no claim rule.
Differences from the other arm in points, mean over splits, with the wider of a paired t
and a split-bootstrap 95% interval.

Runs: 70. Failed: none.

| Contrast | Splits | auc | sens_normal@0.98 | sens_normal@0.99 | sens_normal@0.9999 | recall_fraud@0.98 | recall_fraud@0.99 | recall_fraud@0.9999 |
|---|---|---|---|---|---|---|---|---|
| ar_band_normal - ce | 10 | -0.01 (-0.04 to +0.02) | +0.19 (-0.58 to +0.96) | -0.76 (-1.73 to +0.21) | -0.74 (-2.24 to +0.76) | +0.10 (-0.12 to +0.32) | +0.10 (-0.12 to +0.32) | -0.79 (-4.42 to +2.83) |
| ar_sum_normal - ce | 10 | -0.15 (-0.25 to -0.05) | -1.35 (-3.73 to +1.03) | -2.41 (-5.26 to +0.44) | -6.32 (-11.75 to -0.90) | -0.10 (-0.50 to +0.30) | -0.30 (-0.64 to +0.05) | +5.25 (-2.45 to +12.95) |
| ar_band_fraud - ce | 10 | -0.02 (-0.12 to +0.08) | +2.42 (-1.78 to +6.62) | +0.98 (-2.90 to +4.85) | -1.78 (-4.31 to +0.74) | -0.50 (-0.87 to -0.12) | +0.00 (-0.33 to +0.33) | -5.54 (-8.84 to -2.25) |
| ar_sum_fraud - ce | 10 | -0.02 (-0.12 to +0.08) | +2.42 (-1.78 to +6.62) | +0.98 (-2.90 to +4.85) | -1.78 (-4.31 to +0.74) | -0.50 (-0.87 to -0.12) | +0.00 (-0.33 to +0.33) | -5.54 (-8.84 to -2.25) |
| matched_band_normal - ce | 10 | +0.02 (+0.01 to +0.03) | +0.69 (-0.31 to +1.69) | +0.00 (-0.58 to +0.58) | +0.22 (-0.69 to +1.14) | +0.10 (-0.12 to +0.32) | +0.10 (-0.12 to +0.32) | -1.49 (-4.16 to +1.19) |
| matched_band_fraud - ce | 10 | -0.02 (-0.11 to +0.07) | +2.46 (-1.74 to +6.65) | +1.13 (-2.69 to +4.95) | -1.66 (-3.45 to +0.14) | -0.50 (-0.87 to -0.12) | +0.00 (-0.33 to +0.33) | -5.94 (-8.63 to -3.25) |
| ar_band_normal - matched_band_normal | 10 | -0.03 (-0.07 to +0.01) | -0.50 (-1.49 to +0.49) | -0.76 (-1.92 to +0.39) | -0.96 (-3.21 to +1.29) | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) | +0.69 (-2.39 to +3.77) |
| ar_band_fraud - matched_band_fraud | 10 | -0.00 (-0.03 to +0.03) | -0.04 (-0.71 to +0.63) | -0.15 (-1.11 to +0.81) | -0.13 (-1.04 to +0.78) | +0.00 (-0.33 to +0.33) | +0.00 (+0.00 to +0.00) | +0.40 (-0.91 to +1.70) |

Means per arm (fractions):

| Arm | auc | sens_normal@0.98 | sens_normal@0.99 | sens_normal@0.9999 | recall_fraud@0.98 | recall_fraud@0.99 | recall_fraud@0.9999 |
|---|---|---|---|---|---|---|---|
| ce | 0.976 | 0.602 | 0.454 | 0.276 | 0.908 | 0.891 | 0.649 |
| ar_band_normal | 0.976 | 0.604 | 0.446 | 0.269 | 0.909 | 0.892 | 0.641 |
| ar_sum_normal | 0.975 | 0.589 | 0.430 | 0.213 | 0.907 | 0.888 | 0.701 |
| ar_band_fraud | 0.976 | 0.626 | 0.463 | 0.258 | 0.903 | 0.891 | 0.593 |
| ar_sum_fraud | 0.976 | 0.626 | 0.463 | 0.258 | 0.903 | 0.891 | 0.593 |
| matched_band_normal | 0.977 | 0.609 | 0.454 | 0.278 | 0.909 | 0.892 | 0.634 |
| matched_band_fraud | 0.976 | 0.627 | 0.465 | 0.259 | 0.903 | 0.891 | 0.589 |
