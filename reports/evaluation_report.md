# SPARC-R Evaluation Report

Date: 2026-06-11

## Setup

- Eval scenes: sizes [(3, 3), (4, 4), (5, 5)], 6 seeds per size (seed base 5000, disjoint from training seeds)
- Online step budget: pieces x 6
- GNN checkpoint: `models/spatial_gnn.pt`

## 1. Offline pair metrics (held-out scenes)

Top-k accuracy: fraction of pieces whose k best-scored partners include a true neighbor. Pose error: predicted relative pose vs ground truth on true adjacent pairs.

| scorer | top-1 acc | top-5 acc | pose xy err (px) | pose rot err (deg) |
|---|---|---|---|---|
| baseline | 0.994 | 1.000 | 0.0 | 0.0 |
| gnn | 0.970 | 1.000 | 22.4 | 22.7 |
| blend | 0.985 | 1.000 | 0.0 | 0.0 |


## 2. Uncertainty calibration

ECE = expected calibration error of compatibility vs adjacency. unc-err corr = Pearson correlation between predicted uncertainty and actual error (higher is better).

| scorer | ECE | Brier | unc-err corr | pairs |
|---|---|---|---|---|
| baseline | 0.753 | 0.687 | 0.189 | 5472 |
| gnn | 0.066 | 0.074 | 0.458 | 5472 |
| blend | 0.547 | 0.382 | -0.002 | 5472 |


![reliability diagram](calibration.png)

## 3. System configurations A-E (online, full cognitive loop)

Success = puzzle fully solved within the step budget. Attempts = simulator executions on solved runs. Recovery = P(success at t+1 | failure at t).

| configuration | success rate | attempts (solved) | pieces placed | recovery rate | failure streak |
|---|---|---|---|---|---|
| A_baseline | 0.94 | 16.1 | 0.98 | 0.00 | 2.8 |
| B_gnn_only | 0.06 | 24.0 | 0.36 | 0.00 | 87.9 |
| C_baseline_gnn | 0.72 | 13.2 | 0.89 | 0.00 | 35.3 |
| D_plus_memory | 1.00 | 16.1 | 1.00 | 0.77 | 0.4 |
| E_plus_rules | 1.00 | 16.2 | 1.00 | 0.90 | 0.5 |


## 4. Ablation highlights

- **Memory (D vs C):** success rate 0.72 -> 1.00; failure recovery rate 0.00 -> 0.77. Without memory the loop reranks identically after a failure and stalls on the first wrong hypothesis.
- **Symbolic rules (E vs D):** attempts on solved runs 16.1 -> 16.2; success rate 1.00 -> 1.00.

## 5. Robustness under perception degradation

Observed edge colors and tab/blank classifications are corrupted (simulated detector errors); the simulator ground truth stays clean. Systems below run with memory + rules enabled.

| condition | top-1 baseline | top-1 GNN | top-1 blend | success: baseline system | success: blend system |
|---|---|---|---|---|---|
| clean | 1.00 | 0.93 | 0.96 | 1.00 | 1.00 |
| color_noise_0.10 | 0.52 | 0.77 | 0.76 | 0.67 | 0.83 |
| color_noise_0.20 | 0.26 | 0.60 | 0.60 | 0.33 | 0.33 |
| edge_flips_0.15 | 0.99 | 0.92 | 0.95 | 0.83 | 0.83 |
| periodic_texture | 0.20 | 0.44 | 0.49 | 0.33 | 0.67 |


![robustness](robustness.png)

## Notes & caveats

- Configurations A-C share the no-memory limitation by design: they measure raw scorer quality inside the loop, not a deployable system.
- An earlier version of this study exposed a brittleness: a hard tab/tab veto in the compatibility model made the true hypothesis unproposable when one edge was misclassified (success 0.33 under edge flips). The geometric gate is now soft (same-type observations stay proposable at low rank), recovering success to ~0.83.
- Pose rotation labels are 0 deg for canonical eval scenes; the GNN's rotation head is exercised by rotation-augmented training/validation (see training curve and `models/spatial_gnn.history.json`).
- The GNN sees scattered (uninformative) positions and per-side mean edge colors; its pair signal comes from learned color/shape feature matching, not position.

![training curve](training_curve.png)
