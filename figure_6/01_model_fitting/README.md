# 1. Fit the acquisition law

This stage uses 384 PRnet calibration trajectories across 12 calibration burn-ins. These are distinct from the benchmark pilot training in stage 2. STATE calibration does not supply active coefficients.

1. `fit_first10.py`: original first-ten-increment estimation.
2. `select_frozen_s.py`: median of 12 new-line/new-drug burn-in estimates, rounded to 239.38 cells.
3. `fit_coverage.py`: fit coverage slopes and amplitude using the 8,000-cell endpoint.
4. `fit_similarity.py`: fit a free intercept and cell/drug similarity coefficients on 336 trajectories, excluding old-line/old-drug from this step only.
5. `policy.py`: the frozen finite-gain acquisition scoring rule.

Use the root `scripts/run.py fit` entry point after downloading and materializing data. `results/frozen_policy/PARAMETERS.json` is the manuscript reference. Recomputed fits are separate outputs and do not overwrite it or silently change the online policy. Code provenance and full fitting inputs are recovered from the archived fitting package.

The calibration illustration panels are historical outputs; the final shared coefficient fit and its predictions are under `results/comparison_beta8000_20261117/`. This distinction is retained rather than treating descriptive per-group lines as final model coefficients.
