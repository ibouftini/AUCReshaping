Scope: effusion, NIH ChestX-ray14, end-to-end fine-tuning, 98% specificity on disease.
Sensitivity on no-effusion images at 98% specificity on effusion images, in points.
Disease cases behind the threshold: 93.
Failed runs: none.

## Conclusion, by the rules fixed before unblinding

- Case C: no advantage over the baseline or a tuned class weight was shown in this setup.
- Targeting (P1): inconclusive.
- V1, the control is not below CE: pass.
- V2, comparable extra gradient, control over AUCReshaping: fail (ratio 1.128).
- CE test AUC 0.8072; below the published range: no.
- Sign differs at the validation threshold: ['P1', 'P2', 'P3'].

## Selection rule: val_sens (primary)

| Contrast | Ours minus | Absolute | Difference | 95% interval | Bootstrap | Paired t | Width: seeds | Width: patients | Seeds with a gain | Failed seeds | At validation threshold | Realised specificity difference | Wording |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | aucreshape_6x minus matched_random_6x | 25.35 vs 25.88 | -0.53 | [-1.88, +0.75] | [-1.88, +0.75] | [-1.58, +0.53] | 1.71 | 1.58 | 5/10 | none | +0.04 [-0.73, +0.82] | -0.00 | inconclusive |
| P2 | aucreshape minus weighted_bce | 25.53 vs 25.63 | -0.10 | [-1.60, +1.14] | [-1.60, +1.14] | [-1.32, +1.12] | 1.95 | 1.64 | 4/10 | none | +0.13 [-0.82, +1.08] | +0.03 | inconclusive |
| P3 | aucreshape minus ce | 25.53 vs 25.91 | -0.38 | [-1.27, +0.50] | [-1.27, +0.50] | [-1.11, +0.35] | 1.19 | 1.04 | 4/10 | none | +0.24 [-0.38, +0.87] | -0.02 | inconclusive |

Secondary: AUCReshaping at about 6x minus each arm, without Holm correction.

| S1 | aucreshape_6x minus matched_above_6x | 25.35 vs 26.32 | -0.97 | [-2.81, +0.68] | [-2.81, +0.68] | [-2.01, +0.07] | 1.73 | 2.57 | 2/10 | none | -0.02 [-1.57, +1.54] | -0.08 | inconclusive |
| S2 | aucreshape_6x minus weighted_bce | 25.35 vs 25.63 | -0.28 | [-1.64, +0.89] | [-1.64, +0.89] | [-1.13, +0.57] | 1.37 | 1.60 | 4/10 | none | -0.00 [-1.09, +1.08] | -0.01 | inconclusive |
| S3 | aucreshape_6x minus ce | 25.35 vs 25.91 | -0.56 | [-1.74, +0.73] | [-1.74, +0.73] | [-1.46, +0.33] | 1.47 | 1.63 | 3/10 | none | +0.11 [-0.76, +0.98] | -0.05 | inconclusive |

Checks: a control below CE would make a gain look like targeting.

| C1 | matched_random_6x minus ce | 25.88 vs 25.91 | -0.04 | [-1.01, +1.20] | [-1.01, +1.20] | [-0.60, +0.53] | 0.89 | 1.57 | 6/10 | none | +0.07 [-0.47, +0.61] | -0.05 | check, not a claim: inconclusive |
| C2 | matched_above_6x minus ce | 26.32 vs 25.91 | +0.41 | [-1.12, +1.95] | [-1.12, +1.95] | [-0.46, +1.27] | 1.34 | 2.33 | 9/10 | none | +0.13 [-0.96, +1.22] | +0.02 | check, not a claim: inconclusive |

| Arm | Seed | Epoch | Test ROC | No Finding only | At validation threshold | Realised specificity | AUC | pAUC |
|---|---|---|---|---|---|---|---|---|
| ce | 2000 | 7 | 25.35 | 36.90 | 14.28 | 99.14 | 0.8078 | 0.5710 |
| ce | 2001 | 9 | 25.80 | 36.54 | 14.76 | 99.29 | 0.8026 | 0.5748 |
| ce | 2002 | 5 | 25.98 | 37.93 | 13.82 | 99.25 | 0.8089 | 0.5746 |
| ce | 2003 | 5 | 25.23 | 37.32 | 14.75 | 99.29 | 0.8093 | 0.5751 |
| ce | 2004 | 5 | 26.35 | 37.89 | 13.10 | 99.27 | 0.8065 | 0.5757 |
| ce | 2005 | 4 | 26.25 | 37.74 | 14.20 | 99.38 | 0.8075 | 0.5760 |
| ce | 2006 | 9 | 25.11 | 36.75 | 13.79 | 99.27 | 0.8059 | 0.5727 |
| ce | 2007 | 8 | 25.05 | 36.55 | 14.31 | 99.31 | 0.8077 | 0.5753 |
| ce | 2008 | 4 | 26.58 | 39.20 | 14.34 | 99.27 | 0.8078 | 0.5785 |
| ce | 2009 | 4 | 27.44 | 40.24 | 14.79 | 99.27 | 0.8077 | 0.5834 |
| aucreshape | 2000 | 9 | 24.25 | 35.99 | 15.07 | 99.16 | 0.8062 | 0.5729 |
| aucreshape | 2001 | 9 | 25.14 | 35.66 | 14.50 | 99.23 | 0.8030 | 0.5748 |
| aucreshape | 2002 | 5 | 25.88 | 37.70 | 14.20 | 99.21 | 0.8094 | 0.5729 |
| aucreshape | 2003 | 9 | 23.49 | 35.25 | 15.06 | 99.33 | 0.8078 | 0.5761 |
| aucreshape | 2004 | 5 | 26.52 | 38.21 | 13.15 | 99.29 | 0.8077 | 0.5768 |
| aucreshape | 2005 | 4 | 26.86 | 38.38 | 13.03 | 99.40 | 0.8086 | 0.5755 |
| aucreshape | 2006 | 8 | 26.20 | 38.16 | 15.32 | 99.18 | 0.8090 | 0.5757 |
| aucreshape | 2007 | 8 | 25.31 | 36.85 | 13.25 | 99.40 | 0.8084 | 0.5749 |
| aucreshape | 2008 | 10 | 24.48 | 36.31 | 15.18 | 99.10 | 0.8046 | 0.5734 |
| aucreshape | 2009 | 4 | 27.19 | 40.06 | 15.77 | 99.23 | 0.8086 | 0.5835 |
| weighted_bce | 2000 | 7 | 24.49 | 35.97 | 13.76 | 99.18 | 0.8092 | 0.5699 |
| weighted_bce | 2001 | 5 | 26.78 | 39.30 | 15.54 | 99.16 | 0.8086 | 0.5793 |
| weighted_bce | 2002 | 7 | 24.10 | 34.89 | 12.31 | 99.42 | 0.8089 | 0.5707 |
| weighted_bce | 2003 | 7 | 25.75 | 37.50 | 14.01 | 99.29 | 0.8081 | 0.5733 |
| weighted_bce | 2004 | 9 | 24.24 | 35.03 | 15.21 | 99.12 | 0.8096 | 0.5711 |
| weighted_bce | 2005 | 6 | 25.38 | 36.38 | 14.27 | 99.23 | 0.8064 | 0.5736 |
| weighted_bce | 2006 | 6 | 26.24 | 38.02 | 14.39 | 99.27 | 0.8078 | 0.5768 |
| weighted_bce | 2007 | 8 | 26.28 | 37.77 | 13.72 | 99.21 | 0.8106 | 0.5729 |
| weighted_bce | 2008 | 5 | 26.92 | 39.39 | 13.92 | 99.29 | 0.8110 | 0.5784 |
| weighted_bce | 2009 | 8 | 26.12 | 37.33 | 16.13 | 99.10 | 0.8103 | 0.5728 |
| aucreshape_6x | 2000 | 9 | 24.32 | 36.64 | 16.75 | 99.03 | 0.8076 | 0.5723 |
| aucreshape_6x | 2001 | 6 | 27.28 | 39.23 | 14.36 | 99.21 | 0.8054 | 0.5779 |
| aucreshape_6x | 2002 | 5 | 25.25 | 37.00 | 12.42 | 99.27 | 0.8098 | 0.5699 |
| aucreshape_6x | 2003 | 9 | 23.95 | 35.95 | 16.22 | 99.06 | 0.8078 | 0.5728 |
| aucreshape_6x | 2004 | 9 | 24.12 | 35.07 | 14.30 | 99.16 | 0.8094 | 0.5702 |
| aucreshape_6x | 2005 | 4 | 26.05 | 37.32 | 13.26 | 99.31 | 0.8096 | 0.5748 |
| aucreshape_6x | 2006 | 9 | 25.31 | 37.28 | 13.92 | 99.23 | 0.8074 | 0.5716 |
| aucreshape_6x | 2007 | 5 | 26.15 | 37.95 | 13.60 | 99.38 | 0.8105 | 0.5775 |
| aucreshape_6x | 2008 | 8 | 24.29 | 36.08 | 14.12 | 99.29 | 0.8047 | 0.5735 |
| aucreshape_6x | 2009 | 4 | 26.77 | 39.65 | 14.27 | 99.27 | 0.8086 | 0.5826 |
| matched_random_6x | 2000 | 9 | 24.72 | 36.09 | 16.18 | 98.97 | 0.8084 | 0.5744 |
| matched_random_6x | 2001 | 8 | 25.83 | 36.89 | 14.28 | 99.27 | 0.8112 | 0.5737 |
| matched_random_6x | 2002 | 5 | 25.06 | 36.61 | 14.12 | 99.10 | 0.8112 | 0.5700 |
| matched_random_6x | 2003 | 7 | 26.08 | 37.95 | 14.24 | 99.23 | 0.8082 | 0.5739 |
| matched_random_6x | 2004 | 7 | 26.45 | 38.32 | 13.02 | 99.27 | 0.8104 | 0.5738 |
| matched_random_6x | 2005 | 6 | 25.90 | 36.92 | 13.61 | 99.29 | 0.8078 | 0.5749 |
| matched_random_6x | 2006 | 6 | 26.21 | 37.92 | 14.01 | 99.29 | 0.8074 | 0.5775 |
| matched_random_6x | 2007 | 8 | 25.31 | 36.49 | 14.30 | 99.21 | 0.8102 | 0.5735 |
| matched_random_6x | 2008 | 5 | 27.13 | 39.41 | 13.75 | 99.42 | 0.8121 | 0.5789 |
| matched_random_6x | 2009 | 8 | 26.06 | 37.13 | 15.27 | 99.16 | 0.8114 | 0.5737 |
| matched_above_6x | 2000 | 2 | 25.92 | 37.76 | 12.61 | 99.29 | 0.7910 | 0.5739 |
| matched_above_6x | 2001 | 6 | 26.52 | 39.08 | 15.33 | 99.23 | 0.8001 | 0.5772 |
| matched_above_6x | 2002 | 4 | 26.16 | 38.99 | 15.78 | 99.38 | 0.7996 | 0.5845 |
| matched_above_6x | 2003 | 9 | 26.34 | 38.44 | 14.59 | 99.27 | 0.8023 | 0.5805 |
| matched_above_6x | 2004 | 9 | 26.71 | 38.84 | 15.71 | 99.23 | 0.8007 | 0.5711 |
| matched_above_6x | 2005 | 6 | 26.65 | 39.70 | 14.94 | 99.16 | 0.8018 | 0.5737 |
| matched_above_6x | 2006 | 7 | 26.86 | 39.45 | 13.89 | 99.38 | 0.8030 | 0.5780 |
| matched_above_6x | 2007 | 5 | 26.63 | 38.70 | 14.95 | 99.29 | 0.8007 | 0.5805 |
| matched_above_6x | 2008 | 2 | 26.59 | 39.09 | 12.84 | 99.33 | 0.7934 | 0.5764 |
| matched_above_6x | 2009 | 7 | 24.81 | 35.51 | 12.76 | 99.42 | 0.8007 | 0.5752 |

Noise floor, CE repeats: {'pairs': 45, 'median_abs': 0.8589168019868154, 'p95_abs': 2.184086350176709, 'max_abs': 2.3864743528512697}

## Selection rule: val_loss

| Contrast | Ours minus | Absolute | Difference | 95% interval | Bootstrap | Paired t | Width: seeds | Width: patients | Seeds with a gain | Failed seeds | At validation threshold | Realised specificity difference | Wording |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | aucreshape_6x minus matched_random_6x | 24.57 vs 26.55 | -1.98 | [-3.52, -0.54] | [-3.52, -0.54] | [-3.15, -0.80] | 1.90 | 1.83 | 1/10 | none | +0.64 [-0.67, +1.96] | -0.08 | sensitivity analysis, not a claim: loss, size uncertain |
| P2 | aucreshape minus weighted_bce | 26.05 vs 26.25 | -0.20 | [-1.02, +0.92] | [-1.02, +0.92] | [-0.78, +0.37] | 0.95 | 1.33 | 5/10 | none | -0.26 [-1.25, +0.74] | +0.01 | sensitivity analysis, not a claim: inconclusive |
| P3 | aucreshape minus ce | 26.05 vs 25.98 | +0.08 | [-0.66, +0.99] | [-0.66, +0.99] | [-0.44, +0.59] | 0.82 | 0.92 | 5/10 | none | -1.24 [-2.00, -0.49] | +0.09 | sensitivity analysis, not a claim: no difference larger than 1 point |

Secondary: AUCReshaping at about 6x minus each arm, without Holm correction.

| S1 | aucreshape_6x minus matched_above_6x | 24.57 vs 26.17 | -1.60 | [-3.35, +0.20] | [-3.35, +0.20] | [-2.59, -0.60] | 1.61 | 2.86 | 2/10 | none | -0.54 [-2.13, +1.05] | -0.03 | sensitivity analysis, not a claim: inconclusive |
| S2 | aucreshape_6x minus weighted_bce | 24.57 vs 26.25 | -1.68 | [-2.95, -0.32] | [-2.95, -0.32] | [-2.68, -0.68] | 1.65 | 1.60 | 1/10 | none | +0.17 [-1.49, +1.83] | -0.05 | sensitivity analysis, not a claim: loss, size uncertain |
| S3 | aucreshape_6x minus ce | 24.57 vs 25.98 | -1.40 | [-2.75, -0.05] | [-2.75, -0.05] | [-2.46, -0.35] | 1.66 | 1.66 | 2/10 | none | -0.82 [-1.84, +0.20] | +0.02 | sensitivity analysis, not a claim: loss, size uncertain |

Checks: a control below CE would make a gain look like targeting.

| C1 | matched_random_6x minus ce | 26.55 vs 25.98 | +0.57 | [-0.57, +1.75] | [-0.57, +1.75] | [-0.25, +1.40] | 1.30 | 1.59 | 6/10 | none | -1.46 [-2.45, -0.47] | +0.10 | check, not a claim: inconclusive |
| C2 | matched_above_6x minus ce | 26.17 vs 25.98 | +0.19 | [-1.27, +1.64] | [-1.27, +1.64] | [-0.64, +1.02] | 1.35 | 2.32 | 7/10 | none | -0.28 [-1.10, +0.54] | +0.05 | check, not a claim: inconclusive |

| Arm | Seed | Epoch | Test ROC | No Finding only | At validation threshold | Realised specificity | AUC | pAUC |
|---|---|---|---|---|---|---|---|---|
| ce | 2000 | 7 | 25.35 | 36.90 | 14.28 | 99.14 | 0.8078 | 0.5710 |
| ce | 2001 | 8 | 26.31 | 38.09 | 13.06 | 99.29 | 0.8088 | 0.5757 |
| ce | 2002 | 5 | 25.98 | 37.93 | 13.82 | 99.25 | 0.8089 | 0.5746 |
| ce | 2003 | 5 | 25.23 | 37.32 | 14.75 | 99.29 | 0.8093 | 0.5751 |
| ce | 2004 | 5 | 26.35 | 37.89 | 13.10 | 99.27 | 0.8065 | 0.5757 |
| ce | 2005 | 3 | 26.65 | 39.11 | 12.45 | 99.44 | 0.8076 | 0.5779 |
| ce | 2006 | 9 | 25.11 | 36.75 | 13.79 | 99.27 | 0.8059 | 0.5727 |
| ce | 2007 | 5 | 26.43 | 38.22 | 14.39 | 99.33 | 0.8086 | 0.5781 |
| ce | 2008 | 7 | 25.61 | 37.98 | 14.11 | 99.23 | 0.8070 | 0.5751 |
| ce | 2009 | 6 | 26.75 | 39.52 | 14.94 | 99.27 | 0.8081 | 0.5799 |
| aucreshape | 2000 | 7 | 24.40 | 35.97 | 13.94 | 99.18 | 0.8096 | 0.5701 |
| aucreshape | 2001 | 8 | 27.12 | 38.82 | 12.26 | 99.36 | 0.8095 | 0.5776 |
| aucreshape | 2002 | 3 | 26.48 | 38.99 | 10.94 | 99.46 | 0.8098 | 0.5780 |
| aucreshape | 2003 | 5 | 24.86 | 36.70 | 12.84 | 99.40 | 0.8107 | 0.5731 |
| aucreshape | 2004 | 4 | 26.58 | 38.26 | 10.51 | 99.51 | 0.8089 | 0.5751 |
| aucreshape | 2005 | 7 | 26.66 | 38.72 | 10.98 | 99.42 | 0.8083 | 0.5748 |
| aucreshape | 2006 | 7 | 26.63 | 39.05 | 14.39 | 99.25 | 0.8083 | 0.5808 |
| aucreshape | 2007 | 5 | 26.20 | 38.00 | 13.06 | 99.36 | 0.8098 | 0.5770 |
| aucreshape | 2008 | 7 | 25.01 | 37.10 | 12.80 | 99.33 | 0.8082 | 0.5734 |
| aucreshape | 2009 | 6 | 26.56 | 39.30 | 14.52 | 99.38 | 0.8088 | 0.5793 |
| weighted_bce | 2000 | 6 | 26.07 | 38.14 | 13.37 | 99.40 | 0.8081 | 0.5759 |
| weighted_bce | 2001 | 6 | 26.74 | 38.27 | 13.52 | 99.25 | 0.8057 | 0.5736 |
| weighted_bce | 2002 | 2 | 26.56 | 39.34 | 12.54 | 99.36 | 0.8059 | 0.5775 |
| weighted_bce | 2003 | 1 | 26.29 | 38.46 | 9.65 | 99.53 | 0.7977 | 0.5762 |
| weighted_bce | 2004 | 2 | 26.56 | 38.44 | 10.46 | 99.51 | 0.8039 | 0.5782 |
| weighted_bce | 2005 | 7 | 26.97 | 39.10 | 11.44 | 99.44 | 0.8081 | 0.5749 |
| weighted_bce | 2006 | 6 | 26.24 | 38.02 | 14.39 | 99.27 | 0.8078 | 0.5768 |
| weighted_bce | 2007 | 5 | 26.52 | 38.21 | 14.27 | 99.27 | 0.8102 | 0.5755 |
| weighted_bce | 2008 | 7 | 24.92 | 36.66 | 13.83 | 99.27 | 0.8089 | 0.5720 |
| weighted_bce | 2009 | 9 | 25.64 | 36.91 | 15.35 | 99.27 | 0.8082 | 0.5769 |
| aucreshape_6x | 2000 | 7 | 24.76 | 36.31 | 14.57 | 99.21 | 0.8100 | 0.5717 |
| aucreshape_6x | 2001 | 6 | 27.28 | 39.23 | 14.36 | 99.21 | 0.8054 | 0.5779 |
| aucreshape_6x | 2002 | 8 | 23.77 | 34.94 | 10.99 | 99.46 | 0.8095 | 0.5714 |
| aucreshape_6x | 2003 | 10 | 22.28 | 33.10 | 13.69 | 99.23 | 0.8070 | 0.5668 |
| aucreshape_6x | 2004 | 9 | 24.12 | 35.07 | 14.30 | 99.16 | 0.8094 | 0.5702 |
| aucreshape_6x | 2005 | 7 | 26.05 | 38.13 | 11.41 | 99.48 | 0.8087 | 0.5755 |
| aucreshape_6x | 2006 | 8 | 25.94 | 38.15 | 12.84 | 99.29 | 0.8093 | 0.5752 |
| aucreshape_6x | 2007 | 7 | 23.55 | 35.06 | 11.49 | 99.48 | 0.8072 | 0.5703 |
| aucreshape_6x | 2008 | 10 | 22.96 | 33.72 | 13.05 | 99.21 | 0.8065 | 0.5677 |
| aucreshape_6x | 2009 | 9 | 25.01 | 36.56 | 13.80 | 99.29 | 0.8074 | 0.5726 |
| matched_random_6x | 2000 | 1 | 26.10 | 38.83 | 10.93 | 99.40 | 0.8006 | 0.5773 |
| matched_random_6x | 2001 | 6 | 26.76 | 38.82 | 13.22 | 99.29 | 0.8068 | 0.5772 |
| matched_random_6x | 2002 | 2 | 26.71 | 39.52 | 11.94 | 99.36 | 0.8064 | 0.5787 |
| matched_random_6x | 2003 | 3 | 27.19 | 39.31 | 10.84 | 99.48 | 0.8062 | 0.5772 |
| matched_random_6x | 2004 | 9 | 25.12 | 35.52 | 11.62 | 99.38 | 0.8106 | 0.5732 |
| matched_random_6x | 2005 | 2 | 26.61 | 38.85 | 10.72 | 99.46 | 0.8034 | 0.5770 |
| matched_random_6x | 2006 | 7 | 27.54 | 39.93 | 13.87 | 99.36 | 0.8107 | 0.5810 |
| matched_random_6x | 2007 | 5 | 25.81 | 37.81 | 12.64 | 99.38 | 0.8112 | 0.5768 |
| matched_random_6x | 2008 | 5 | 27.13 | 39.41 | 13.75 | 99.42 | 0.8121 | 0.5789 |
| matched_random_6x | 2009 | 9 | 26.54 | 37.91 | 14.54 | 99.25 | 0.8101 | 0.5768 |
| matched_above_6x | 2000 | 4 | 26.16 | 37.67 | 13.90 | 99.25 | 0.7992 | 0.5762 |
| matched_above_6x | 2001 | 4 | 27.19 | 39.79 | 12.44 | 99.46 | 0.7978 | 0.5829 |
| matched_above_6x | 2002 | 4 | 26.16 | 38.99 | 15.78 | 99.38 | 0.7996 | 0.5845 |
| matched_above_6x | 2003 | 10 | 23.93 | 34.02 | 14.53 | 99.06 | 0.8046 | 0.5660 |
| matched_above_6x | 2004 | 4 | 27.04 | 39.52 | 12.53 | 99.48 | 0.7974 | 0.5800 |
| matched_above_6x | 2005 | 3 | 26.13 | 38.44 | 13.19 | 99.31 | 0.7963 | 0.5756 |
| matched_above_6x | 2006 | 5 | 27.05 | 39.79 | 12.98 | 99.31 | 0.8007 | 0.5818 |
| matched_above_6x | 2007 | 5 | 26.63 | 38.70 | 14.95 | 99.29 | 0.8007 | 0.5805 |
| matched_above_6x | 2008 | 2 | 26.59 | 39.09 | 12.84 | 99.33 | 0.7934 | 0.5764 |
| matched_above_6x | 2009 | 7 | 24.81 | 35.51 | 12.76 | 99.42 | 0.8007 | 0.5752 |

Noise floor, CE repeats: {'pairs': 45, 'median_abs': 0.7020727863215228, 'p95_abs': 1.4937816410354383, 'max_abs': 1.637405673894353}

## Boosted share, overlap and extra gradient, per epoch

- weighted_bce: boosted not logged; overlap by count not logged; overlap by gradient not logged; extra gradient not logged; share of batches at the weight cap not logged
- matched_above_6x: boosted 0.63, 0.67, 0.67, 0.64, 0.63, 0.62, 0.62, 0.59, 0.59, 0.57; overlap by count 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00; overlap by gradient 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00; extra gradient 9528.00, 2793.38, 1909.67, 2029.04, 2126.85, 2070.56, 1915.35, 2158.28, 1969.60, 2069.06; share of batches at the weight cap 0.81, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00
- matched_random_6x: boosted 0.53, 0.67, 0.65, 0.63, 0.62, 0.60, 0.58, 0.56, 0.55, 0.53; overlap by count 0.57, 0.67, 0.65, 0.63, 0.62, 0.60, 0.59, 0.56, 0.55, 0.54; overlap by gradient 0.87, 0.96, 0.96, 0.96, 0.96, 0.96, 0.96, 0.95, 0.95, 0.95; extra gradient 27021.12, 27910.41, 27545.97, 27296.26, 27077.95, 26895.29, 26742.46, 26519.24, 26341.78, 26108.15; share of batches at the weight cap 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00
- aucreshape: boosted 0.56, 0.67, 0.64, 0.62, 0.60, 0.58, 0.56, 0.54, 0.52, 0.50; overlap by count not logged; overlap by gradient not logged; extra gradient 4543.40, 4801.88, 4635.88, 4513.93, 4414.67, 4317.78, 4229.09, 4138.25, 4046.04, 3939.35; share of batches at the weight cap 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00
- aucreshape_6x: boosted 0.55, 0.66, 0.65, 0.62, 0.60, 0.58, 0.56, 0.54, 0.52, 0.50; overlap by count not logged; overlap by gradient not logged; extra gradient 22314.07, 24594.46, 24472.62, 24331.91, 24161.05, 24061.60, 23975.53, 23807.45, 23640.97, 23468.31; share of batches at the weight cap 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00
- ce: boosted not logged; overlap by count not logged; overlap by gradient not logged; extra gradient not logged; share of batches at the weight cap not logged