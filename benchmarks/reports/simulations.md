Synthetic confirmation (S13e, study 2). Sensitivity at 98% specificity, in points.

Jobs: 30; missing: none; failed: none; duplicates: none; code: ['853a1eda07569d5128acb2298127447c7b636b4b27861f5bceace95a29cb4146'].

## Prediction 1: the lead

| Regime | Minus | Difference | Holm p | Confirmed |
|---|---|---|---|---|
| rare | ce | +4.61 [+3.01, +6.22] | 0.0060 | yes |
| rare | weighted_bce | +2.10 [+1.12, +3.08] | 0.0060 | yes |
| rare | matched_random | +2.31 [+1.27, +3.36] | 0.0060 | yes |
| paper | ce | +2.34 [+1.48, +3.32] | 0.0060 | yes |
| paper | weighted_bce | +1.97 [+0.71, +3.29] | 0.0060 | yes |
| paper | matched_random | +2.75 [+1.57, +3.97] | 0.0060 | yes |

## Prediction 2: the loss

-3.13 [-4.03, -2.23] against weighted BCE: confirmed.

## Prediction 3: elsewhere, AUCReshaping minus its matched random control

| Job | Arm | Difference | Result |
|---|---|---|---|
| S-6, mlp_256_256_20000, rare, 20 | aucreshape | -0.43 [-0.77, -0.17] | within 1 point |
| S-6, mlp_256_256_20000, paper, 20 | aucreshape_6x | -0.42 [-1.00, +0.01] | within 1 point |
| S-6, mlp_256_256_2000, paper, 20 | aucreshape_6x | +0.52 [-0.16, +0.96] | within 1 point |
| S-7, 1000_0.02, rare, 20 | aucreshape | -0.22 [-0.51, +0.03] | within 1 point |
| S-7, 1000_0.02, paper, 20 | aucreshape_6x | +0.09 [-0.30, +0.50] | within 1 point |
| S-7, 200_0.005, rare, 20 | aucreshape | -0.63 [-1.19, -0.10] | inconclusive |
| S-7, 200_0.005, paper, 20 | aucreshape_6x | -0.18 [-0.71, +0.44] | within 1 point |
| S-6, mlp_32_2000, rare, 20 | aucreshape | -0.06 [-0.30, +0.18] | within 1 point |
| S-6, mlp_32_2000, paper, 20 | aucreshape_6x | -0.12 [-0.57, +0.20] | within 1 point |
| S-6, linear_20000, rare, 20 | aucreshape | -0.01 [-0.07, +0.08] | within 1 point |
| S-6, linear_20000, paper, 20 | aucreshape_6x | -0.05 [-0.22, +0.17] | within 1 point |
| S-6, mlp_32_20000, rare, 20 | aucreshape | +0.05 [-0.13, +0.21] | within 1 point |
| S-6, mlp_32_20000, paper, 20 | aucreshape_6x | +0.06 [-0.24, +0.36] | within 1 point |
| S-7, 200_0.1, rare, 20 | aucreshape | +0.03 [-0.33, +0.39] | within 1 point |
| S-7, 200_0.1, paper, 20 | aucreshape_6x | -0.11 [-0.71, +0.49] | within 1 point |
| S-7, 200_0.02, rare, 20 | aucreshape | -0.34 [-0.79, +0.12] | within 1 point |
| S-7, 200_0.02, paper, 20 | aucreshape_6x | -0.35 [-1.02, +0.37] | inconclusive |
| S-7, 50_0.02, rare, 20 | aucreshape | -0.03 [-0.12, +0.04] | within 1 point |
| S-7, 50_0.02, paper, 20 | aucreshape_6x | -0.42 [-0.97, +0.06] | within 1 point |
| S-8, 0.02, rare, 20 | aucreshape | -0.00 [-0.18, +0.18] | within 1 point |
| S-8, 0.02, paper, 20 | aucreshape_6x | +0.11 [-0.19, +0.41] | within 1 point |
| S-8, 0.05, rare, 20 | aucreshape | +0.05 [-0.10, +0.18] | within 1 point |
| S-8, 0.05, paper, 20 | aucreshape_6x | +0.11 [-0.18, +0.39] | within 1 point |
| S-8, 0.1, rare, 20 | aucreshape | +0.24 [+0.03, +0.44] | within 1 point |
| S-8, 0.1, paper, 20 | aucreshape_6x | +0.10 [-0.17, +0.37] | within 1 point |

## Speed check: 60 epochs, against weighted BCE

- rare: +0.20 [-1.04, +1.43], gain remains: no
- paper: +3.79 [+1.99, +5.60], gain remains: yes

## The lab's conclusions, one by one

| Job | Minus | Lab | New | Result |
|---|---|---|---|---|
| S-7, 200_0.1, paper, 20 | ce | -0.16 [-0.32, -0.01] | -0.13 [-0.21, -0.02] | confirmed |
| S-7, 200_0.1, paper, 20 | matched_above | -0.19 [-0.36, -0.04] | -0.10 [-0.20, -0.00] | confirmed |
| S-6, mlp_32_20000, rare, 20 | ce | +0.98 [+0.64, +1.40] | +0.79 [+0.56, +1.05] | confirmed |
| S-6, mlp_32_20000, rare, 20 | matched_above | +0.52 [+0.24, +0.83] | +0.51 [+0.32, +0.70] | confirmed |
| S-7, 50_0.02, paper, 20 | weighted_bce | +0.37 [+0.03, +1.16] | +0.48 [+0.13, +1.05] | confirmed |
| S-6, mlp_256_256_2000, rare, 20 | weighted_bce | -1.98 [-3.02, -0.89] | -3.13 [-4.03, -2.23] | confirmed |
| S-6, mlp_256_256_2000, rare, 20 | matched_random | -1.60 [-2.68, -0.69] | -3.08 [-3.90, -2.26] | confirmed |
| S-6, mlp_256_256_2000, rare, 20 | matched_above | -1.37 [-2.20, -0.60] | -2.84 [-3.67, -2.01] | confirmed |
| S-7, 200_0.02, rare, 20 | ce | +2.38 [+1.69, +3.05] | +1.98 [+1.51, +2.43] | confirmed |
| S-7, 200_0.02, rare, 20 | matched_above | +0.77 [+0.25, +1.46] | +0.22 [-0.30, +0.73] | not confirmed |
| S-8, 0.05, rare, 20 | ce | +0.42 [+0.08, +0.77] | +0.38 [+0.11, +0.62] | confirmed |
| S-6, linear_2000, rare, 20 | ce | +3.94 [+2.64, +5.17] | +4.61 [+3.01, +6.22] | confirmed |
| S-6, linear_2000, rare, 20 | weighted_bce | +2.14 [+1.08, +3.28] | +2.10 [+1.12, +3.08] | confirmed |
| S-6, linear_2000, rare, 20 | matched_random | +1.36 [+0.89, +1.83] | +2.31 [+1.27, +3.36] | confirmed |
| S-6, linear_2000, rare, 20 | matched_above | +4.59 [+3.31, +5.83] | +5.24 [+3.63, +6.86] | confirmed |
| S-7, 1000_0.02, rare, 20 | weighted_bce | -0.48 [-0.91, -0.28] | -0.54 [-0.86, -0.27] | confirmed |
| S-6, mlp_256_256_20000, rare, 20 | weighted_bce | -0.36 [-0.64, -0.03] | -0.37 [-0.65, -0.11] | confirmed |
| S-6, mlp_256_256_20000, rare, 20 | matched_random | -0.40 [-0.66, -0.10] | -0.43 [-0.77, -0.17] | confirmed |
| S-6, mlp_256_256_20000, rare, 20 | matched_above | -0.47 [-0.84, -0.08] | -0.34 [-0.68, -0.05] | confirmed |
| S-6, linear_2000, paper, 20 | ce | +2.23 [+1.26, +3.11] | +2.34 [+1.48, +3.32] | confirmed |
| S-6, linear_2000, paper, 20 | weighted_bce | +1.46 [+0.48, +2.27] | +1.97 [+0.71, +3.29] | confirmed |
| S-6, linear_2000, paper, 20 | matched_random | +2.08 [+1.06, +3.04] | +2.75 [+1.57, +3.97] | confirmed |
| S-6, linear_2000, paper, 20 | matched_above | +3.82 [+2.65, +4.86] | +4.67 [+3.46, +5.88] | confirmed |
| S-8, 0.1, rare, 20 | weighted_bce | +0.21 [+0.04, +0.34] | +0.16 [-0.03, +0.35] | not confirmed |
| S-8, 0.1, rare, 20 | matched_random | +0.24 [+0.06, +0.38] | +0.24 [+0.03, +0.44] | confirmed |
| S-8, 0.1, rare, 20 | matched_above | -0.48 [-0.94, -0.04] | -0.45 [-0.74, -0.21] | confirmed |
| S-7, 200_0.005, rare, 20 | ce | +3.46 [+2.42, +4.40] | +2.94 [+2.10, +3.61] | confirmed |
| S-6, mlp_32_2000, rare, 20 | ce | +0.82 [+0.34, +1.37] | +1.21 [+0.93, +1.49] | confirmed |
| S-7, 200_0.1, rare, 20 | ce | +1.21 [+0.79, +1.77] | +1.27 [+0.93, +1.61] | confirmed |
| S-7, 200_0.1, rare, 20 | matched_above | +0.83 [+0.33, +1.49] | +0.81 [+0.48, +1.14] | confirmed |
| S-8, 0.02, rare, 20 | ce | +1.01 [+0.75, +1.36] | +0.86 [+0.60, +1.09] | confirmed |
| S-8, 0.02, rare, 20 | matched_above | +0.56 [+0.31, +0.81] | +0.50 [+0.32, +0.71] | confirmed |

## Every contrast

| Job | Arm | Minus | Arm's sensitivity | Difference | Wording | At the validation threshold (paired t) |
|---|---|---|---|---|---|---|
| S-6, mlp_256_256_20000, rare, 20 | aucreshape | ce | 39.9 | +0.53 [+0.16, +0.84] | no difference larger than 1 point | +0.71 [+0.33, +1.09] |
| S-6, mlp_256_256_20000, rare, 20 | aucreshape | weighted_bce | 39.9 | -0.37 [-0.65, -0.11] | no difference larger than 1 point | -0.36 [-0.68, -0.05] |
| S-6, mlp_256_256_20000, rare, 20 | aucreshape | matched_random | 39.9 | -0.43 [-0.77, -0.17] | no difference larger than 1 point | -0.48 [-0.78, -0.18] |
| S-6, mlp_256_256_20000, rare, 20 | aucreshape | matched_above | 39.9 | -0.34 [-0.68, -0.05] | no difference larger than 1 point | -0.36 [-0.72, -0.00] |
| S-6, mlp_256_256_20000, paper, 20 | aucreshape | ce | 43.3 | -0.14 [-0.37, +0.10] | no difference larger than 1 point | -0.16 [-0.35, +0.03] |
| S-6, mlp_256_256_20000, paper, 20 | aucreshape | weighted_bce | 43.3 | -0.14 [-0.33, +0.13] | no difference larger than 1 point | -0.13 [-0.27, +0.01] |
| S-6, mlp_256_256_20000, paper, 20 | aucreshape | matched_random | 43.3 | -0.08 [-0.28, +0.25] | no difference larger than 1 point | -0.05 [-0.13, +0.03] |
| S-6, mlp_256_256_20000, paper, 20 | aucreshape | matched_above | 43.3 | -0.25 [-0.69, +0.07] | no difference larger than 1 point | -0.30 [-0.62, +0.02] |
| S-6, mlp_256_256_20000, paper, 20 | aucreshape_6x | ce | 41.8 | -1.64 [-2.31, -0.95] | loss, size uncertain | -0.87 [-1.50, -0.25] |
| S-6, mlp_256_256_20000, paper, 20 | aucreshape_6x | weighted_bce | 41.8 | -1.64 [-2.28, -0.94] | loss, size uncertain | -0.85 [-1.45, -0.25] |
| S-6, mlp_256_256_20000, paper, 20 | aucreshape_6x | matched_random_6x | 41.8 | -0.42 [-1.00, +0.01] | no difference larger than 1 point | +0.10 [-0.36, +0.55] |
| S-6, mlp_256_256_2000, rare, 20 | aucreshape | ce | 33.7 | -0.06 [-0.60, +0.51] | no difference larger than 1 point | -0.22 [-1.10, +0.66] |
| S-6, mlp_256_256_2000, rare, 20 | aucreshape | weighted_bce | 33.7 | -3.13 [-4.03, -2.23] | loss of at least about 1 point | -3.92 [-5.37, -2.46] |
| S-6, mlp_256_256_2000, rare, 20 | aucreshape | matched_random | 33.7 | -3.08 [-3.90, -2.26] | loss of at least about 1 point | -3.09 [-4.44, -1.74] |
| S-6, mlp_256_256_2000, rare, 20 | aucreshape | matched_above | 33.7 | -2.84 [-3.67, -2.01] | loss of at least about 1 point | -2.93 [-4.08, -1.77] |
| S-6, mlp_256_256_2000, paper, 20 | aucreshape | ce | 39.1 | -0.04 [-0.31, +0.17] | no difference larger than 1 point | -0.09 [-0.23, +0.04] |
| S-6, mlp_256_256_2000, paper, 20 | aucreshape | weighted_bce | 39.1 | -0.05 [-0.20, +0.08] | no difference larger than 1 point | -0.02 [-0.08, +0.04] |
| S-6, mlp_256_256_2000, paper, 20 | aucreshape | matched_random | 39.1 | +0.02 [-0.06, +0.08] | no difference larger than 1 point | -0.00 [-0.10, +0.10] |
| S-6, mlp_256_256_2000, paper, 20 | aucreshape | matched_above | 39.1 | -0.05 [-0.25, +0.15] | no difference larger than 1 point | -0.00 [-0.12, +0.11] |
| S-6, mlp_256_256_2000, paper, 20 | aucreshape_6x | ce | 37.0 | -2.08 [-3.02, -1.33] | loss of at least about 1 point | -0.49 [-2.02, +1.03] |
| S-6, mlp_256_256_2000, paper, 20 | aucreshape_6x | weighted_bce | 37.0 | -2.09 [-2.91, -1.35] | loss of at least about 1 point | -0.42 [-1.89, +1.04] |
| S-6, mlp_256_256_2000, paper, 20 | aucreshape_6x | matched_random_6x | 37.0 | +0.52 [-0.16, +0.96] | no difference larger than 1 point | -0.43 [-1.53, +0.68] |
| S-7, 1000_0.02, rare, 20 | aucreshape | ce | 39.3 | +0.29 [-0.05, +0.62] | no difference larger than 1 point | +0.34 [+0.02, +0.66] |
| S-7, 1000_0.02, rare, 20 | aucreshape | weighted_bce | 39.3 | -0.54 [-0.86, -0.27] | no difference larger than 1 point | -0.57 [-0.83, -0.31] |
| S-7, 1000_0.02, rare, 20 | aucreshape | matched_random | 39.3 | -0.22 [-0.51, +0.03] | no difference larger than 1 point | -0.15 [-0.43, +0.12] |
| S-7, 1000_0.02, rare, 20 | aucreshape | matched_above | 39.3 | +0.15 [-0.17, +0.44] | no difference larger than 1 point | +0.13 [-0.19, +0.44] |
| S-7, 1000_0.02, paper, 20 | aucreshape | ce | 44.3 | -0.72 [-1.30, -0.27] | loss, size uncertain | -0.60 [-0.98, -0.21] |
| S-7, 1000_0.02, paper, 20 | aucreshape | weighted_bce | 44.3 | -0.54 [-1.11, -0.12] | loss, size uncertain | -0.47 [-0.79, -0.15] |
| S-7, 1000_0.02, paper, 20 | aucreshape | matched_random | 44.3 | -0.12 [-0.49, +0.15] | no difference larger than 1 point | -0.01 [-0.14, +0.12] |
| S-7, 1000_0.02, paper, 20 | aucreshape | matched_above | 44.3 | -0.39 [-1.14, +0.04] | inconclusive | -1.01 [-1.59, -0.43] |
| S-7, 1000_0.02, paper, 20 | aucreshape_6x | ce | 44.4 | -0.60 [-1.34, -0.14] | loss, size uncertain | -0.69 [-1.13, -0.24] |
| S-7, 1000_0.02, paper, 20 | aucreshape_6x | weighted_bce | 44.4 | -0.43 [-1.16, +0.01] | inconclusive | -0.56 [-0.93, -0.19] |
| S-7, 1000_0.02, paper, 20 | aucreshape_6x | matched_random_6x | 44.4 | +0.09 [-0.30, +0.50] | no difference larger than 1 point | +0.05 [-0.21, +0.30] |
| S-7, 200_0.005, rare, 20 | aucreshape | ce | 35.1 | +2.94 [+2.10, +3.61] | gain of at least about 1 point | +2.69 [+2.05, +3.33] |
| S-7, 200_0.005, rare, 20 | aucreshape | weighted_bce | 35.1 | -1.13 [-1.80, -0.48] | loss, size uncertain | -1.07 [-1.62, -0.52] |
| S-7, 200_0.005, rare, 20 | aucreshape | matched_random | 35.1 | -0.63 [-1.19, -0.10] | loss, size uncertain | -0.73 [-1.30, -0.16] |
| S-7, 200_0.005, rare, 20 | aucreshape | matched_above | 35.1 | +0.28 [-0.45, +0.88] | no difference larger than 1 point | +0.13 [-0.34, +0.60] |
| S-7, 200_0.005, paper, 20 | aucreshape | ce | 42.9 | -0.10 [-0.18, +0.16] | no difference larger than 1 point | -0.02 [-0.12, +0.08] |
| S-7, 200_0.005, paper, 20 | aucreshape | weighted_bce | 42.9 | -0.00 [-0.04, +0.04] | no difference larger than 1 point | +0.02 [-0.01, +0.04] |
| S-7, 200_0.005, paper, 20 | aucreshape | matched_random | 42.9 | -0.02 [-0.07, +0.03] | no difference larger than 1 point | +0.00 [-0.03, +0.03] |
| S-7, 200_0.005, paper, 20 | aucreshape | matched_above | 42.9 | -0.10 [-0.28, +0.20] | no difference larger than 1 point | -0.01 [-0.11, +0.09] |
| S-7, 200_0.005, paper, 20 | aucreshape_6x | ce | 42.4 | -0.60 [-1.63, +0.44] | inconclusive | -0.12 [-0.96, +0.71] |
| S-7, 200_0.005, paper, 20 | aucreshape_6x | weighted_bce | 42.4 | -0.50 [-1.58, +0.49] | inconclusive | -0.09 [-0.85, +0.67] |
| S-7, 200_0.005, paper, 20 | aucreshape_6x | matched_random_6x | 42.4 | -0.18 [-0.71, +0.44] | no difference larger than 1 point | -0.05 [-0.39, +0.29] |
| S-6, linear_2000, rare, 60 | aucreshape | ce | 34.8 | +3.80 [+2.32, +5.28] | gain of at least about 1 point | +4.40 [+2.28, +6.51] |
| S-6, linear_2000, rare, 60 | aucreshape | weighted_bce | 34.8 | +0.20 [-1.04, +1.43] | inconclusive | +0.11 [-1.60, +1.81] |
| S-6, linear_2000, rare, 60 | aucreshape | matched_random | 34.8 | +1.06 [+0.13, +1.99] | gain, size uncertain | +0.35 [-0.83, +1.52] |
| S-6, linear_2000, rare, 60 | aucreshape | matched_above | 34.8 | +6.98 [+4.92, +9.04] | gain of at least about 1 point | +7.36 [+5.00, +9.71] |
| S-6, linear_2000, paper, 60 | aucreshape | ce | 42.4 | +2.56 [+1.52, +3.62] | gain of at least about 1 point | +4.89 [+3.22, +6.56] |
| S-6, linear_2000, paper, 60 | aucreshape | weighted_bce | 42.4 | +3.79 [+1.99, +5.60] | gain of at least about 1 point | +3.78 [+1.46, +6.11] |
| S-6, linear_2000, paper, 60 | aucreshape | matched_random | 42.4 | +3.93 [+2.22, +5.65] | gain of at least about 1 point | +5.88 [+3.54, +8.22] |
| S-6, linear_2000, paper, 60 | aucreshape | matched_above | 42.4 | +7.84 [+5.65, +10.02] | gain of at least about 1 point | +8.75 [+6.05, +11.45] |
| S-6, linear_2000, paper, 60 | aucreshape_6x | ce | 41.5 | +1.60 [+0.94, +2.42] | gain, size uncertain | +2.93 [+1.89, +3.97] |
| S-6, linear_2000, paper, 60 | aucreshape_6x | weighted_bce | 41.5 | +2.83 [+1.23, +4.44] | gain of at least about 1 point | +1.83 [-0.35, +4.00] |
| S-6, linear_2000, paper, 60 | aucreshape_6x | matched_random_6x | 41.5 | +1.40 [+0.70, +2.12] | gain, size uncertain | +2.79 [+1.58, +4.01] |
| S-6, linear_2000, rare, 20 | aucreshape | ce | 33.4 | +4.61 [+3.01, +6.22] | gain of at least about 1 point | +5.31 [+3.41, +7.21] |
| S-6, linear_2000, rare, 20 | aucreshape | weighted_bce | 33.4 | +2.10 [+1.12, +3.08] | gain of at least about 1 point | +2.26 [+0.91, +3.62] |
| S-6, linear_2000, rare, 20 | aucreshape | matched_random | 33.4 | +2.31 [+1.27, +3.36] | gain of at least about 1 point | +1.88 [+0.52, +3.24] |
| S-6, linear_2000, rare, 20 | aucreshape | matched_above | 33.4 | +5.24 [+3.63, +6.86] | gain of at least about 1 point | +5.67 [+3.82, +7.52] |
| S-6, linear_2000, paper, 20 | aucreshape | ce | 40.3 | +2.34 [+1.48, +3.32] | gain of at least about 1 point | +4.07 [+2.56, +5.58] |
| S-6, linear_2000, paper, 20 | aucreshape | weighted_bce | 40.3 | +1.97 [+0.71, +3.29] | gain, size uncertain | +3.00 [+1.62, +4.38] |
| S-6, linear_2000, paper, 20 | aucreshape | matched_random | 40.3 | +2.75 [+1.57, +3.97] | gain of at least about 1 point | +4.04 [+2.61, +5.47] |
| S-6, linear_2000, paper, 20 | aucreshape | matched_above | 40.3 | +4.67 [+3.46, +5.88] | gain of at least about 1 point | +5.84 [+3.65, +8.03] |
| S-6, linear_2000, paper, 20 | aucreshape_6x | ce | 39.5 | +1.55 [+1.02, +2.22] | gain of at least about 1 point | +2.67 [+1.50, +3.84] |
| S-6, linear_2000, paper, 20 | aucreshape_6x | weighted_bce | 39.5 | +1.19 [+0.13, +2.20] | gain, size uncertain | +1.60 [+0.49, +2.72] |
| S-6, linear_2000, paper, 20 | aucreshape_6x | matched_random_6x | 39.5 | +1.36 [+0.73, +2.05] | gain, size uncertain | +2.67 [+1.68, +3.65] |
| S-6, mlp_32_2000, rare, 20 | aucreshape | ce | 34.4 | +1.21 [+0.93, +1.49] | gain, size uncertain | +1.64 [+1.18, +2.11] |
| S-6, mlp_32_2000, rare, 20 | aucreshape | weighted_bce | 34.4 | +0.60 [+0.32, +0.87] | no difference larger than 1 point | +0.66 [+0.22, +1.10] |
| S-6, mlp_32_2000, rare, 20 | aucreshape | matched_random | 34.4 | -0.06 [-0.30, +0.18] | no difference larger than 1 point | +0.04 [-0.39, +0.46] |
| S-6, mlp_32_2000, rare, 20 | aucreshape | matched_above | 34.4 | +0.02 [-0.34, +0.37] | no difference larger than 1 point | -0.11 [-0.85, +0.64] |
| S-6, mlp_32_2000, paper, 20 | aucreshape | ce | 35.3 | -0.10 [-0.22, -0.01] | no difference larger than 1 point | -0.09 [-0.19, +0.02] |
| S-6, mlp_32_2000, paper, 20 | aucreshape | weighted_bce | 35.3 | +0.03 [-0.15, +0.11] | no difference larger than 1 point | -0.01 [-0.07, +0.04] |
| S-6, mlp_32_2000, paper, 20 | aucreshape | matched_random | 35.3 | -0.05 [-0.27, +0.10] | no difference larger than 1 point | -0.05 [-0.13, +0.02] |
| S-6, mlp_32_2000, paper, 20 | aucreshape | matched_above | 35.3 | -0.12 [-0.33, +0.03] | no difference larger than 1 point | -0.09 [-0.20, +0.03] |
| S-6, mlp_32_2000, paper, 20 | aucreshape_6x | ce | 33.8 | -1.61 [-2.20, -1.06] | loss of at least about 1 point | -0.95 [-2.19, +0.30] |
| S-6, mlp_32_2000, paper, 20 | aucreshape_6x | weighted_bce | 33.8 | -1.48 [-2.09, -0.99] | loss, size uncertain | -0.88 [-2.06, +0.30] |
| S-6, mlp_32_2000, paper, 20 | aucreshape_6x | matched_random_6x | 33.8 | -0.12 [-0.57, +0.20] | no difference larger than 1 point | +0.02 [-0.65, +0.69] |
| S-6, linear_20000, rare, 20 | aucreshape | ce | 41.0 | -0.10 [-0.18, -0.02] | no difference larger than 1 point | +0.06 [-0.02, +0.13] |
| S-6, linear_20000, rare, 20 | aucreshape | weighted_bce | 41.0 | +0.03 [-0.07, +0.13] | no difference larger than 1 point | +0.06 [-0.02, +0.13] |
| S-6, linear_20000, rare, 20 | aucreshape | matched_random | 41.0 | -0.01 [-0.07, +0.08] | no difference larger than 1 point | +0.06 [-0.01, +0.13] |
| S-6, linear_20000, rare, 20 | aucreshape | matched_above | 41.0 | -0.02 [-0.14, +0.08] | no difference larger than 1 point | +0.07 [-0.10, +0.25] |
| S-6, linear_20000, paper, 20 | aucreshape | ce | 46.2 | -0.06 [-0.19, +0.13] | no difference larger than 1 point | +0.24 [+0.08, +0.41] |
| S-6, linear_20000, paper, 20 | aucreshape | weighted_bce | 46.2 | -0.01 [-0.04, +0.05] | no difference larger than 1 point | -0.02 [-0.06, +0.01] |
| S-6, linear_20000, paper, 20 | aucreshape | matched_random | 46.2 | -0.02 [-0.07, +0.07] | no difference larger than 1 point | +0.06 [-0.01, +0.12] |
| S-6, linear_20000, paper, 20 | aucreshape | matched_above | 46.2 | -0.06 [-0.18, +0.16] | no difference larger than 1 point | +0.19 [+0.02, +0.37] |
| S-6, linear_20000, paper, 20 | aucreshape_6x | ce | 46.2 | -0.10 [-0.33, +0.28] | no difference larger than 1 point | +1.00 [+0.52, +1.47] |
| S-6, linear_20000, paper, 20 | aucreshape_6x | weighted_bce | 46.2 | -0.04 [-0.26, +0.25] | no difference larger than 1 point | +0.73 [+0.35, +1.11] |
| S-6, linear_20000, paper, 20 | aucreshape_6x | matched_random_6x | 46.2 | -0.05 [-0.22, +0.17] | no difference larger than 1 point | +0.19 [-0.00, +0.38] |
| S-6, mlp_32_20000, rare, 20 | aucreshape | ce | 39.9 | +0.79 [+0.56, +1.05] | gain, size uncertain | +0.88 [+0.54, +1.22] |
| S-6, mlp_32_20000, rare, 20 | aucreshape | weighted_bce | 39.9 | +0.03 [-0.16, +0.19] | no difference larger than 1 point | -0.05 [-0.23, +0.14] |
| S-6, mlp_32_20000, rare, 20 | aucreshape | matched_random | 39.9 | +0.05 [-0.13, +0.21] | no difference larger than 1 point | -0.10 [-0.26, +0.06] |
| S-6, mlp_32_20000, rare, 20 | aucreshape | matched_above | 39.9 | +0.51 [+0.32, +0.70] | no difference larger than 1 point | +0.39 [+0.17, +0.61] |
| S-6, mlp_32_20000, paper, 20 | aucreshape | ce | 44.0 | -0.09 [-0.18, +0.02] | no difference larger than 1 point | -0.07 [-0.15, +0.01] |
| S-6, mlp_32_20000, paper, 20 | aucreshape | weighted_bce | 44.0 | +0.02 [-0.06, +0.07] | no difference larger than 1 point | -0.01 [-0.02, +0.00] |
| S-6, mlp_32_20000, paper, 20 | aucreshape | matched_random | 44.0 | +0.03 [-0.06, +0.08] | no difference larger than 1 point | -0.00 [-0.02, +0.02] |
| S-6, mlp_32_20000, paper, 20 | aucreshape | matched_above | 44.0 | -0.10 [-0.27, +0.05] | no difference larger than 1 point | -0.08 [-0.17, +0.02] |
| S-6, mlp_32_20000, paper, 20 | aucreshape_6x | ce | 43.9 | -0.21 [-0.56, +0.05] | no difference larger than 1 point | -0.58 [-1.01, -0.15] |
| S-6, mlp_32_20000, paper, 20 | aucreshape_6x | weighted_bce | 43.9 | -0.10 [-0.48, +0.14] | no difference larger than 1 point | -0.52 [-0.92, -0.13] |
| S-6, mlp_32_20000, paper, 20 | aucreshape_6x | matched_random_6x | 43.9 | +0.06 [-0.24, +0.36] | no difference larger than 1 point | -0.03 [-0.15, +0.09] |
| S-7, 200_0.1, rare, 20 | aucreshape | ce | 37.1 | +1.27 [+0.93, +1.61] | gain, size uncertain | +1.83 [+1.23, +2.43] |
| S-7, 200_0.1, rare, 20 | aucreshape | weighted_bce | 37.1 | +0.33 [-0.04, +0.71] | no difference larger than 1 point | +0.21 [-0.42, +0.84] |
| S-7, 200_0.1, rare, 20 | aucreshape | matched_random | 37.1 | +0.03 [-0.33, +0.39] | no difference larger than 1 point | -0.01 [-0.55, +0.53] |
| S-7, 200_0.1, rare, 20 | aucreshape | matched_above | 37.1 | +0.81 [+0.48, +1.14] | gain, size uncertain | +1.14 [+0.48, +1.80] |
| S-7, 200_0.1, paper, 20 | aucreshape | ce | 38.5 | -0.13 [-0.21, -0.02] | no difference larger than 1 point | -0.16 [-0.29, -0.04] |
| S-7, 200_0.1, paper, 20 | aucreshape | weighted_bce | 38.5 | +0.02 [-0.05, +0.07] | no difference larger than 1 point | -0.01 [-0.06, +0.04] |
| S-7, 200_0.1, paper, 20 | aucreshape | matched_random | 38.5 | -0.01 [-0.08, +0.04] | no difference larger than 1 point | -0.06 [-0.13, +0.01] |
| S-7, 200_0.1, paper, 20 | aucreshape | matched_above | 38.5 | -0.10 [-0.20, -0.00] | no difference larger than 1 point | -0.14 [-0.30, +0.03] |
| S-7, 200_0.1, paper, 20 | aucreshape_6x | ce | 37.1 | -1.61 [-2.12, -1.09] | loss of at least about 1 point | -0.65 [-1.50, +0.20] |
| S-7, 200_0.1, paper, 20 | aucreshape_6x | weighted_bce | 37.1 | -1.45 [-2.00, -0.94] | loss, size uncertain | -0.50 [-1.33, +0.33] |
| S-7, 200_0.1, paper, 20 | aucreshape_6x | matched_random_6x | 37.1 | -0.11 [-0.71, +0.49] | no difference larger than 1 point | +0.24 [-0.26, +0.75] |
| S-7, 200_0.02, rare, 20 | aucreshape | ce | 35.5 | +1.98 [+1.51, +2.43] | gain of at least about 1 point | +2.07 [+1.60, +2.54] |
| S-7, 200_0.02, rare, 20 | aucreshape | weighted_bce | 35.5 | -0.31 [-0.76, +0.13] | no difference larger than 1 point | -0.30 [-0.75, +0.16] |
| S-7, 200_0.02, rare, 20 | aucreshape | matched_random | 35.5 | -0.34 [-0.79, +0.12] | no difference larger than 1 point | +0.03 [-0.39, +0.45] |
| S-7, 200_0.02, rare, 20 | aucreshape | matched_above | 35.5 | +0.22 [-0.30, +0.73] | no difference larger than 1 point | +0.44 [-0.13, +1.01] |
| S-7, 200_0.02, paper, 20 | aucreshape | ce | 41.1 | -0.17 [-0.36, +0.07] | no difference larger than 1 point | -0.15 [-0.28, -0.02] |
| S-7, 200_0.02, paper, 20 | aucreshape | weighted_bce | 41.1 | -0.03 [-0.20, +0.13] | no difference larger than 1 point | -0.02 [-0.06, +0.02] |
| S-7, 200_0.02, paper, 20 | aucreshape | matched_random | 41.1 | -0.07 [-0.22, +0.11] | no difference larger than 1 point | -0.04 [-0.09, +0.02] |
| S-7, 200_0.02, paper, 20 | aucreshape | matched_above | 41.1 | -0.21 [-0.41, +0.08] | no difference larger than 1 point | -0.14 [-0.30, +0.02] |
| S-7, 200_0.02, paper, 20 | aucreshape_6x | ce | 40.0 | -1.21 [-1.79, -0.36] | loss, size uncertain | -0.27 [-0.74, +0.20] |
| S-7, 200_0.02, paper, 20 | aucreshape_6x | weighted_bce | 40.0 | -1.07 [-1.68, -0.27] | loss, size uncertain | -0.14 [-0.55, +0.26] |
| S-7, 200_0.02, paper, 20 | aucreshape_6x | matched_random_6x | 40.0 | -0.35 [-1.02, +0.37] | inconclusive | +0.05 [-0.24, +0.34] |
| S-7, 50_0.02, rare, 20 | aucreshape | ce | 26.3 | -0.00 [-0.11, +0.07] | no difference larger than 1 point | -0.11 [-0.23, +0.02] |
| S-7, 50_0.02, rare, 20 | aucreshape | weighted_bce | 26.3 | -1.66 [-2.34, -0.98] | loss, size uncertain | -1.85 [-2.59, -1.11] |
| S-7, 50_0.02, rare, 20 | aucreshape | matched_random | 26.3 | -0.03 [-0.12, +0.04] | no difference larger than 1 point | -0.07 [-0.19, +0.06] |
| S-7, 50_0.02, rare, 20 | aucreshape | matched_above | 26.3 | +0.12 [-0.19, +0.46] | no difference larger than 1 point | +0.03 [-0.22, +0.29] |
| S-7, 50_0.02, paper, 20 | aucreshape | ce | 32.7 | -0.04 [-0.11, +0.04] | no difference larger than 1 point | -0.02 [-0.10, +0.05] |
| S-7, 50_0.02, paper, 20 | aucreshape | weighted_bce | 32.7 | +0.48 [+0.13, +1.05] | gain, size uncertain | +0.40 [-0.13, +0.93] |
| S-7, 50_0.02, paper, 20 | aucreshape | matched_random | 32.7 | -0.06 [-0.19, +0.06] | no difference larger than 1 point | +0.04 [-0.04, +0.12] |
| S-7, 50_0.02, paper, 20 | aucreshape | matched_above | 32.7 | +0.06 [-0.19, +0.29] | no difference larger than 1 point | +0.03 [-0.07, +0.13] |
| S-7, 50_0.02, paper, 20 | aucreshape_6x | ce | 31.5 | -1.27 [-2.10, -0.62] | loss, size uncertain | -0.81 [-1.93, +0.30] |
| S-7, 50_0.02, paper, 20 | aucreshape_6x | weighted_bce | 31.5 | -0.75 [-1.28, -0.15] | loss, size uncertain | -0.39 [-1.18, +0.41] |
| S-7, 50_0.02, paper, 20 | aucreshape_6x | matched_random_6x | 31.5 | -0.42 [-0.97, +0.06] | no difference larger than 1 point | -0.36 [-1.03, +0.31] |
| S-8, 0.02, rare, 20 | aucreshape | ce | 39.9 | +0.86 [+0.60, +1.09] | gain, size uncertain | +0.98 [+0.65, +1.30] |
| S-8, 0.02, rare, 20 | aucreshape | weighted_bce | 39.9 | -0.03 [-0.23, +0.15] | no difference larger than 1 point | -0.04 [-0.23, +0.15] |
| S-8, 0.02, rare, 20 | aucreshape | matched_random | 39.9 | -0.00 [-0.18, +0.18] | no difference larger than 1 point | -0.11 [-0.30, +0.09] |
| S-8, 0.02, rare, 20 | aucreshape | matched_above | 39.9 | +0.50 [+0.32, +0.71] | no difference larger than 1 point | +0.38 [+0.15, +0.61] |
| S-8, 0.02, paper, 20 | aucreshape | ce | 44.0 | -0.02 [-0.17, +0.07] | no difference larger than 1 point | -0.07 [-0.15, +0.01] |
| S-8, 0.02, paper, 20 | aucreshape | weighted_bce | 44.0 | +0.02 [-0.06, +0.06] | no difference larger than 1 point | -0.01 [-0.02, +0.01] |
| S-8, 0.02, paper, 20 | aucreshape | matched_random | 44.0 | +0.03 [-0.07, +0.08] | no difference larger than 1 point | -0.01 [-0.02, +0.01] |
| S-8, 0.02, paper, 20 | aucreshape | matched_above | 44.0 | -0.11 [-0.28, +0.04] | no difference larger than 1 point | -0.07 [-0.17, +0.02] |
| S-8, 0.02, paper, 20 | aucreshape_6x | ce | 43.9 | -0.10 [-0.53, +0.18] | no difference larger than 1 point | -0.60 [-1.03, -0.16] |
| S-8, 0.02, paper, 20 | aucreshape_6x | weighted_bce | 43.9 | -0.06 [-0.45, +0.19] | no difference larger than 1 point | -0.53 [-0.92, -0.14] |
| S-8, 0.02, paper, 20 | aucreshape_6x | matched_random_6x | 43.9 | +0.11 [-0.19, +0.41] | no difference larger than 1 point | -0.04 [-0.16, +0.09] |
| S-8, 0.05, rare, 20 | aucreshape | ce | 35.4 | +0.38 [+0.11, +0.62] | no difference larger than 1 point | +0.98 [+0.65, +1.30] |
| S-8, 0.05, rare, 20 | aucreshape | weighted_bce | 35.4 | -0.00 [-0.14, +0.10] | no difference larger than 1 point | -0.04 [-0.23, +0.15] |
| S-8, 0.05, rare, 20 | aucreshape | matched_random | 35.4 | +0.05 [-0.10, +0.18] | no difference larger than 1 point | -0.11 [-0.30, +0.09] |
| S-8, 0.05, rare, 20 | aucreshape | matched_above | 35.4 | -0.03 [-0.26, +0.20] | no difference larger than 1 point | +0.38 [+0.15, +0.61] |
| S-8, 0.05, paper, 20 | aucreshape | ce | 42.8 | -0.02 [-0.17, +0.07] | no difference larger than 1 point | -0.07 [-0.15, +0.01] |
| S-8, 0.05, paper, 20 | aucreshape | weighted_bce | 42.8 | +0.02 [-0.06, +0.06] | no difference larger than 1 point | -0.01 [-0.02, +0.01] |
| S-8, 0.05, paper, 20 | aucreshape | matched_random | 42.8 | +0.03 [-0.06, +0.08] | no difference larger than 1 point | -0.01 [-0.02, +0.01] |
| S-8, 0.05, paper, 20 | aucreshape | matched_above | 42.8 | -0.10 [-0.27, +0.05] | no difference larger than 1 point | -0.07 [-0.16, +0.02] |
| S-8, 0.05, paper, 20 | aucreshape_6x | ce | 42.7 | -0.09 [-0.50, +0.19] | no difference larger than 1 point | -0.57 [-0.99, -0.15] |
| S-8, 0.05, paper, 20 | aucreshape_6x | weighted_bce | 42.7 | -0.05 [-0.43, +0.20] | no difference larger than 1 point | -0.51 [-0.89, -0.13] |
| S-8, 0.05, paper, 20 | aucreshape_6x | matched_random_6x | 42.7 | +0.11 [-0.18, +0.39] | no difference larger than 1 point | -0.03 [-0.15, +0.09] |
| S-8, 0.1, rare, 20 | aucreshape | ce | 29.4 | -0.17 [-0.53, +0.18] | no difference larger than 1 point | +0.98 [+0.65, +1.30] |
| S-8, 0.1, rare, 20 | aucreshape | weighted_bce | 29.4 | +0.16 [-0.03, +0.35] | no difference larger than 1 point | -0.04 [-0.23, +0.15] |
| S-8, 0.1, rare, 20 | aucreshape | matched_random | 29.4 | +0.24 [+0.03, +0.44] | no difference larger than 1 point | -0.11 [-0.30, +0.09] |
| S-8, 0.1, rare, 20 | aucreshape | matched_above | 29.4 | -0.45 [-0.74, -0.21] | no difference larger than 1 point | +0.38 [+0.15, +0.61] |
| S-8, 0.1, paper, 20 | aucreshape | ce | 40.7 | -0.02 [-0.16, +0.07] | no difference larger than 1 point | -0.06 [-0.14, +0.01] |
| S-8, 0.1, paper, 20 | aucreshape | weighted_bce | 40.7 | +0.02 [-0.05, +0.06] | no difference larger than 1 point | -0.01 [-0.02, +0.01] |
| S-8, 0.1, paper, 20 | aucreshape | matched_random | 40.7 | +0.03 [-0.06, +0.07] | no difference larger than 1 point | -0.01 [-0.02, +0.01] |
| S-8, 0.1, paper, 20 | aucreshape | matched_above | 40.7 | -0.09 [-0.26, +0.05] | no difference larger than 1 point | -0.06 [-0.15, +0.02] |
| S-8, 0.1, paper, 20 | aucreshape_6x | ce | 40.6 | -0.07 [-0.46, +0.20] | no difference larger than 1 point | -0.53 [-0.94, -0.12] |
| S-8, 0.1, paper, 20 | aucreshape_6x | weighted_bce | 40.6 | -0.03 [-0.39, +0.20] | no difference larger than 1 point | -0.47 [-0.84, -0.10] |
| S-8, 0.1, paper, 20 | aucreshape_6x | matched_random_6x | 40.6 | +0.10 [-0.17, +0.37] | no difference larger than 1 point | -0.03 [-0.15, +0.09] |

## Realised specificity at the validation threshold, 98 requested

| Job | Arm | Sensitivity | Specificity |
|---|---|---|---|
| S-6, mlp_256_256_20000, rare, 20 | ce | 39.4 | 97.99 |
| S-6, mlp_256_256_20000, rare, 20 | aucreshape | 40.1 | 97.97 |
| S-6, mlp_256_256_20000, rare, 20 | weighted_bce | 40.5 | 97.97 |
| S-6, mlp_256_256_20000, rare, 20 | matched_random | 40.6 | 97.97 |
| S-6, mlp_256_256_20000, rare, 20 | matched_above | 40.5 | 97.98 |
| S-6, mlp_256_256_20000, paper, 20 | ce | 44.7 | 97.79 |
| S-6, mlp_256_256_20000, paper, 20 | aucreshape | 44.5 | 97.77 |
| S-6, mlp_256_256_20000, paper, 20 | weighted_bce | 44.7 | 97.78 |
| S-6, mlp_256_256_20000, paper, 20 | matched_random | 44.6 | 97.79 |
| S-6, mlp_256_256_20000, paper, 20 | matched_above | 44.8 | 97.79 |
| S-6, mlp_256_256_20000, paper, 20 | aucreshape_6x | 43.8 | 97.71 |
| S-6, mlp_256_256_20000, paper, 20 | matched_random_6x | 43.7 | 97.76 |
| S-6, mlp_256_256_2000, rare, 20 | ce | 34.8 | 97.86 |
| S-6, mlp_256_256_2000, rare, 20 | aucreshape | 34.6 | 97.89 |
| S-6, mlp_256_256_2000, rare, 20 | weighted_bce | 38.5 | 97.81 |
| S-6, mlp_256_256_2000, rare, 20 | matched_random | 37.7 | 97.86 |
| S-6, mlp_256_256_2000, rare, 20 | matched_above | 37.5 | 97.87 |
| S-6, mlp_256_256_2000, paper, 20 | ce | 41.7 | 97.41 |
| S-6, mlp_256_256_2000, paper, 20 | aucreshape | 41.6 | 97.40 |
| S-6, mlp_256_256_2000, paper, 20 | weighted_bce | 41.6 | 97.41 |
| S-6, mlp_256_256_2000, paper, 20 | matched_random | 41.6 | 97.40 |
| S-6, mlp_256_256_2000, paper, 20 | matched_above | 41.6 | 97.42 |
| S-6, mlp_256_256_2000, paper, 20 | aucreshape_6x | 41.2 | 97.11 |
| S-6, mlp_256_256_2000, paper, 20 | matched_random_6x | 41.6 | 97.00 |
| S-7, 1000_0.02, rare, 20 | ce | 39.0 | 98.00 |
| S-7, 1000_0.02, rare, 20 | aucreshape | 39.4 | 97.99 |
| S-7, 1000_0.02, rare, 20 | weighted_bce | 40.0 | 97.99 |
| S-7, 1000_0.02, rare, 20 | matched_random | 39.5 | 98.00 |
| S-7, 1000_0.02, rare, 20 | matched_above | 39.3 | 97.99 |
| S-7, 1000_0.02, paper, 20 | ce | 46.1 | 97.71 |
| S-7, 1000_0.02, paper, 20 | aucreshape | 45.5 | 97.70 |
| S-7, 1000_0.02, paper, 20 | weighted_bce | 46.0 | 97.73 |
| S-7, 1000_0.02, paper, 20 | matched_random | 45.5 | 97.72 |
| S-7, 1000_0.02, paper, 20 | matched_above | 46.5 | 97.64 |
| S-7, 1000_0.02, paper, 20 | aucreshape_6x | 45.4 | 97.72 |
| S-7, 1000_0.02, paper, 20 | matched_random_6x | 45.4 | 97.72 |
| S-7, 200_0.005, rare, 20 | ce | 32.6 | 97.96 |
| S-7, 200_0.005, rare, 20 | aucreshape | 35.3 | 97.97 |
| S-7, 200_0.005, rare, 20 | weighted_bce | 36.4 | 97.96 |
| S-7, 200_0.005, rare, 20 | matched_random | 36.0 | 97.97 |
| S-7, 200_0.005, rare, 20 | matched_above | 35.2 | 97.95 |
| S-7, 200_0.005, paper, 20 | ce | 47.4 | 97.03 |
| S-7, 200_0.005, paper, 20 | aucreshape | 47.4 | 97.04 |
| S-7, 200_0.005, paper, 20 | weighted_bce | 47.3 | 97.05 |
| S-7, 200_0.005, paper, 20 | matched_random | 47.4 | 97.03 |
| S-7, 200_0.005, paper, 20 | matched_above | 47.4 | 97.02 |
| S-7, 200_0.005, paper, 20 | aucreshape_6x | 47.3 | 97.11 |
| S-7, 200_0.005, paper, 20 | matched_random_6x | 47.3 | 97.10 |
| S-6, linear_2000, rare, 60 | ce | 31.5 | 97.91 |
| S-6, linear_2000, rare, 60 | aucreshape | 35.9 | 97.85 |
| S-6, linear_2000, rare, 60 | weighted_bce | 35.7 | 97.85 |
| S-6, linear_2000, rare, 60 | matched_random | 35.5 | 97.75 |
| S-6, linear_2000, rare, 60 | matched_above | 28.5 | 97.87 |
| S-6, linear_2000, paper, 60 | ce | 40.9 | 97.44 |
| S-6, linear_2000, paper, 60 | aucreshape | 45.8 | 97.21 |
| S-6, linear_2000, paper, 60 | weighted_bce | 42.1 | 97.20 |
| S-6, linear_2000, paper, 60 | matched_random | 40.0 | 97.37 |
| S-6, linear_2000, paper, 60 | matched_above | 37.1 | 97.22 |
| S-6, linear_2000, paper, 60 | aucreshape_6x | 43.9 | 97.35 |
| S-6, linear_2000, paper, 60 | matched_random_6x | 41.1 | 97.44 |
| S-6, linear_2000, rare, 20 | ce | 28.9 | 97.95 |
| S-6, linear_2000, rare, 20 | aucreshape | 34.3 | 97.88 |
| S-6, linear_2000, rare, 20 | weighted_bce | 32.0 | 97.88 |
| S-6, linear_2000, rare, 20 | matched_random | 32.4 | 97.81 |
| S-6, linear_2000, rare, 20 | matched_above | 28.6 | 97.91 |
| S-6, linear_2000, paper, 20 | ce | 38.5 | 97.50 |
| S-6, linear_2000, paper, 20 | aucreshape | 42.6 | 97.30 |
| S-6, linear_2000, paper, 20 | weighted_bce | 39.6 | 97.41 |
| S-6, linear_2000, paper, 20 | matched_random | 38.6 | 97.41 |
| S-6, linear_2000, paper, 20 | matched_above | 36.8 | 97.33 |
| S-6, linear_2000, paper, 20 | aucreshape_6x | 41.2 | 97.34 |
| S-6, linear_2000, paper, 20 | matched_random_6x | 38.5 | 97.52 |
| S-6, mlp_32_2000, rare, 20 | ce | 32.8 | 98.03 |
| S-6, mlp_32_2000, rare, 20 | aucreshape | 34.5 | 97.97 |
| S-6, mlp_32_2000, rare, 20 | weighted_bce | 33.8 | 98.00 |
| S-6, mlp_32_2000, rare, 20 | matched_random | 34.4 | 97.99 |
| S-6, mlp_32_2000, rare, 20 | matched_above | 34.6 | 97.97 |
| S-6, mlp_32_2000, paper, 20 | ce | 39.7 | 96.96 |
| S-6, mlp_32_2000, paper, 20 | aucreshape | 39.7 | 96.95 |
| S-6, mlp_32_2000, paper, 20 | weighted_bce | 39.7 | 96.96 |
| S-6, mlp_32_2000, paper, 20 | matched_random | 39.7 | 96.96 |
| S-6, mlp_32_2000, paper, 20 | matched_above | 39.7 | 96.96 |
| S-6, mlp_32_2000, paper, 20 | aucreshape_6x | 38.8 | 96.84 |
| S-6, mlp_32_2000, paper, 20 | matched_random_6x | 38.8 | 96.87 |
| S-6, linear_20000, rare, 20 | ce | 41.1 | 97.99 |
| S-6, linear_20000, rare, 20 | aucreshape | 41.2 | 97.98 |
| S-6, linear_20000, rare, 20 | weighted_bce | 41.1 | 97.98 |
| S-6, linear_20000, rare, 20 | matched_random | 41.1 | 97.98 |
| S-6, linear_20000, rare, 20 | matched_above | 41.1 | 97.98 |
| S-6, linear_20000, paper, 20 | ce | 45.1 | 98.10 |
| S-6, linear_20000, paper, 20 | aucreshape | 45.3 | 98.07 |
| S-6, linear_20000, paper, 20 | weighted_bce | 45.3 | 98.07 |
| S-6, linear_20000, paper, 20 | matched_random | 45.3 | 98.08 |
| S-6, linear_20000, paper, 20 | matched_above | 45.1 | 98.10 |
| S-6, linear_20000, paper, 20 | aucreshape_6x | 46.1 | 97.99 |
| S-6, linear_20000, paper, 20 | matched_random_6x | 45.9 | 98.01 |
| S-6, mlp_32_20000, rare, 20 | ce | 39.0 | 98.00 |
| S-6, mlp_32_20000, rare, 20 | aucreshape | 39.9 | 97.99 |
| S-6, mlp_32_20000, rare, 20 | weighted_bce | 40.0 | 97.99 |
| S-6, mlp_32_20000, rare, 20 | matched_random | 40.0 | 97.97 |
| S-6, mlp_32_20000, rare, 20 | matched_above | 39.5 | 97.98 |
| S-6, mlp_32_20000, paper, 20 | ce | 44.9 | 97.88 |
| S-6, mlp_32_20000, paper, 20 | aucreshape | 44.8 | 97.88 |
| S-6, mlp_32_20000, paper, 20 | weighted_bce | 44.8 | 97.89 |
| S-6, mlp_32_20000, paper, 20 | matched_random | 44.8 | 97.89 |
| S-6, mlp_32_20000, paper, 20 | matched_above | 44.9 | 97.89 |
| S-6, mlp_32_20000, paper, 20 | aucreshape_6x | 44.3 | 97.93 |
| S-6, mlp_32_20000, paper, 20 | matched_random_6x | 44.3 | 97.90 |
| S-7, 200_0.1, rare, 20 | ce | 36.6 | 97.89 |
| S-7, 200_0.1, rare, 20 | aucreshape | 38.4 | 97.83 |
| S-7, 200_0.1, rare, 20 | weighted_bce | 38.2 | 97.82 |
| S-7, 200_0.1, rare, 20 | matched_random | 38.4 | 97.82 |
| S-7, 200_0.1, rare, 20 | matched_above | 37.2 | 97.87 |
| S-7, 200_0.1, paper, 20 | ce | 41.1 | 97.53 |
| S-7, 200_0.1, paper, 20 | aucreshape | 40.9 | 97.54 |
| S-7, 200_0.1, paper, 20 | weighted_bce | 40.9 | 97.55 |
| S-7, 200_0.1, paper, 20 | matched_random | 41.0 | 97.53 |
| S-7, 200_0.1, paper, 20 | matched_above | 41.1 | 97.54 |
| S-7, 200_0.1, paper, 20 | aucreshape_6x | 40.4 | 97.43 |
| S-7, 200_0.1, paper, 20 | matched_random_6x | 40.2 | 97.46 |
| S-7, 200_0.02, rare, 20 | ce | 33.8 | 97.97 |
| S-7, 200_0.02, rare, 20 | aucreshape | 35.9 | 97.96 |
| S-7, 200_0.02, rare, 20 | weighted_bce | 36.2 | 97.97 |
| S-7, 200_0.02, rare, 20 | matched_random | 35.8 | 97.99 |
| S-7, 200_0.02, rare, 20 | matched_above | 35.4 | 97.98 |
| S-7, 200_0.02, paper, 20 | ce | 45.5 | 97.14 |
| S-7, 200_0.02, paper, 20 | aucreshape | 45.4 | 97.15 |
| S-7, 200_0.02, paper, 20 | weighted_bce | 45.4 | 97.14 |
| S-7, 200_0.02, paper, 20 | matched_random | 45.4 | 97.14 |
| S-7, 200_0.02, paper, 20 | matched_above | 45.5 | 97.14 |
| S-7, 200_0.02, paper, 20 | aucreshape_6x | 45.2 | 97.05 |
| S-7, 200_0.02, paper, 20 | matched_random_6x | 45.2 | 97.10 |
| S-7, 50_0.02, rare, 20 | ce | 26.3 | 97.99 |
| S-7, 50_0.02, rare, 20 | aucreshape | 26.2 | 97.99 |
| S-7, 50_0.02, rare, 20 | weighted_bce | 28.1 | 97.96 |
| S-7, 50_0.02, rare, 20 | matched_random | 26.3 | 97.99 |
| S-7, 50_0.02, rare, 20 | matched_above | 26.2 | 97.99 |
| S-7, 50_0.02, paper, 20 | ce | 49.7 | 94.37 |
| S-7, 50_0.02, paper, 20 | aucreshape | 49.7 | 94.36 |
| S-7, 50_0.02, paper, 20 | weighted_bce | 49.3 | 94.29 |
| S-7, 50_0.02, paper, 20 | matched_random | 49.7 | 94.37 |
| S-7, 50_0.02, paper, 20 | matched_above | 49.7 | 94.36 |
| S-7, 50_0.02, paper, 20 | aucreshape_6x | 48.9 | 94.17 |
| S-7, 50_0.02, paper, 20 | matched_random_6x | 49.3 | 94.22 |
| S-8, 0.02, rare, 20 | ce | 39.0 | 98.01 |
| S-8, 0.02, rare, 20 | aucreshape | 40.0 | 97.99 |
| S-8, 0.02, rare, 20 | weighted_bce | 40.0 | 97.99 |
| S-8, 0.02, rare, 20 | matched_random | 40.1 | 97.98 |
| S-8, 0.02, rare, 20 | matched_above | 39.6 | 97.98 |
| S-8, 0.02, paper, 20 | ce | 44.9 | 97.89 |
| S-8, 0.02, paper, 20 | aucreshape | 44.8 | 97.88 |
| S-8, 0.02, paper, 20 | weighted_bce | 44.8 | 97.89 |
| S-8, 0.02, paper, 20 | matched_random | 44.8 | 97.89 |
| S-8, 0.02, paper, 20 | matched_above | 44.9 | 97.89 |
| S-8, 0.02, paper, 20 | aucreshape_6x | 44.3 | 97.93 |
| S-8, 0.02, paper, 20 | matched_random_6x | 44.3 | 97.90 |
| S-8, 0.05, rare, 20 | ce | 39.0 | 97.50 |
| S-8, 0.05, rare, 20 | aucreshape | 40.0 | 97.42 |
| S-8, 0.05, rare, 20 | weighted_bce | 40.0 | 97.41 |
| S-8, 0.05, rare, 20 | matched_random | 40.1 | 97.40 |
| S-8, 0.05, rare, 20 | matched_above | 39.6 | 97.46 |
| S-8, 0.05, paper, 20 | ce | 43.6 | 97.89 |
| S-8, 0.05, paper, 20 | aucreshape | 43.6 | 97.88 |
| S-8, 0.05, paper, 20 | weighted_bce | 43.6 | 97.89 |
| S-8, 0.05, paper, 20 | matched_random | 43.6 | 97.89 |
| S-8, 0.05, paper, 20 | matched_above | 43.6 | 97.89 |
| S-8, 0.05, paper, 20 | aucreshape_6x | 43.1 | 97.93 |
| S-8, 0.05, paper, 20 | matched_random_6x | 43.1 | 97.90 |
| S-8, 0.1, rare, 20 | ce | 39.0 | 96.66 |
| S-8, 0.1, rare, 20 | aucreshape | 40.0 | 96.49 |
| S-8, 0.1, rare, 20 | weighted_bce | 40.0 | 96.46 |
| S-8, 0.1, rare, 20 | matched_random | 40.1 | 96.44 |
| S-8, 0.1, rare, 20 | matched_above | 39.6 | 96.61 |
| S-8, 0.1, paper, 20 | ce | 41.5 | 97.89 |
| S-8, 0.1, paper, 20 | aucreshape | 41.4 | 97.88 |
| S-8, 0.1, paper, 20 | weighted_bce | 41.4 | 97.89 |
| S-8, 0.1, paper, 20 | matched_random | 41.4 | 97.89 |
| S-8, 0.1, paper, 20 | matched_above | 41.5 | 97.89 |
| S-8, 0.1, paper, 20 | aucreshape_6x | 41.0 | 97.93 |
| S-8, 0.1, paper, 20 | matched_random_6x | 41.0 | 97.90 |
