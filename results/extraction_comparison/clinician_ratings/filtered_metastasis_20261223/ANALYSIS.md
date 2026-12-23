# Physician-preference analysis after excluding regional/overall metastasis

Analysis version: `20261223_exclude_metastasis_v1`

Excluded field: `metastasis` (Regional or overall metastasis).
Retained field: `distant_met` (Distant metastasis).

## Audit scope

The analysis started from 2,160 judgments in the preserved four-physician exports. It removed 160 judgments for the regional/overall-metastasis question, including 80 breast cancer and 80 PDAC judgments. The filtered dataset contains 2,000 judgments. The separate distant-metastasis question retains all 160 judgments.

## Primary results

The filtered distribution is 625 harness preferences, 145 baseline preferences, and 1230 ties across 2,000 judgments. There are 770 directional judgments, of which 81.17% favor the harness (note-cluster robust 95% CI 76.75%-84.91%). The tie-inclusive net preference margin is +24.00 percentage points (95% CI +19.87 to +28.13).

| Scope | Directional n | Harness | Baseline | Adjusted probability (95% CI) | Adjusted OR (95% CI) | P value |
|---|---:|---:|---:|---:|---:|---:|
| Overall | 770 | 625 | 145 | 80.69% (76.07%-84.59%) | 4.178 (3.179-5.491) | 1.1e-24 |
| Breast cancer | 389 | 314 | 75 | 80.31% (73.70%-85.58%) | 4.079 (2.803-5.935) | 2.09e-13 |
| PDAC | 381 | 311 | 70 | 81.05% (74.18%-86.43%) | 4.278 (2.873-6.369) | 8.18e-13 |

## Sensitivity results

All four leave-one-physician-out models converged. Adjusted probabilities range from 78.49% to 83.73%.

The six retained core fields contain 880 judgments and 395 directional judgments. The harness accounts for 87.1% of directional core-field judgments.

Pairwise exact agreement ranges from 74.2% to 83.5%. Cohen's kappa ranges from 0.509 to 0.686.

Complete physician, cancer, field, agreement, note-level, and impact results are stored in the CSV files in this directory.

## Boundary

These are physician-preference estimates after the specified field exclusion. They are not estimates of absolute extraction accuracy. The separate staged technical ablation does not use the physician-rating field rows and is unchanged.
