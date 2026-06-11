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
| gnn | 0.962 | 1.000 | 14.6 | 12.4 |
| blend | 0.974 | 1.000 | 0.0 | 0.0 |


## 2. Uncertainty calibration

ECE = expected calibration error of compatibility vs adjacency. unc-err corr = Pearson correlation between predicted uncertainty and actual error (higher is better).

| scorer | ECE | Brier | unc-err corr | pairs |
|---|---|---|---|---|
| baseline | 0.741 | 0.681 | -0.142 | 5472 |
| gnn | 0.018 | 0.034 | 0.437 | 5472 |
| blend | 0.524 | 0.354 | -0.214 | 5472 |


![reliability diagram](calibration.png)

## 3. System configurations A-E (online, full cognitive loop)

Success = puzzle fully solved within the step budget. Attempts = simulator executions on solved runs. Recovery = P(success at t+1 | failure at t).

| configuration | success rate | attempts (solved) | pieces placed | recovery rate | failure streak |
|---|---|---|---|---|---|
| A_baseline | 0.94 | 16.1 | 0.98 | 0.00 | 2.8 |
| B_gnn_only | 0.33 | 11.5 | 0.57 | 0.00 | 71.1 |
| C_baseline_gnn | 0.78 | 15.6 | 0.89 | 0.00 | 20.8 |
| D_plus_memory | 1.00 | 16.0 | 1.00 | 0.88 | 0.3 |
| E_plus_rules | 1.00 | 16.2 | 1.00 | 1.00 | 0.4 |


## 4. Ablation highlights

- **Memory (D vs C):** success rate 0.78 -> 1.00; failure recovery rate 0.00 -> 0.88. Without memory the loop reranks identically after a failure and stalls on the first wrong hypothesis.
- **Symbolic rules (E vs D):** attempts on solved runs 16.0 -> 16.2; success rate 1.00 -> 1.00.

## Notes & caveats

- Configurations A-C share the no-memory limitation by design: they measure raw scorer quality inside the loop, not a deployable system.
- Pose rotation labels are 0 deg for canonical eval scenes; the GNN's rotation head is exercised by rotation-augmented training/validation (see training curve and `models/spatial_gnn.history.json`).
- The GNN sees scattered (uninformative) positions and per-side mean edge colors; its pair signal comes from learned color/shape feature matching, not position.

![training curve](training_curve.png)
