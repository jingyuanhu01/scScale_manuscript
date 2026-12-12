# Figure 6 results — main no-warm-up version

All saved Figure 6 outputs are collected here. The main online protocol has **zero warm-up cells + 500,000 policy-selected cells**, following the same 153,338-cell pilot. Three seeds, all CPU. No scientific outputs were recomputed for this reorganization.

| Folder | Contents and interpretation |
|---|---|
| [model_fitting](model_fitting/) | Final calibration figure and saved pilot calibration measurements used by `fit` |
| [pilot_burnin](pilot_burnin/) | Shared pilot convergence and burn-in results |
| [acquisition](acquisition/) | Corrected acquisition curves restricted to combinations with observed treated cells |
| [virtual_cell](virtual_cell/) | No-warm-up full-panel prediction evaluation and supporting panels B–H |

Start with [observed-only information and coverage](acquisition/Information_and_coverage_observed_only.pdf) and [observed-only total information gain and RMSE](acquisition/Total_information_gain_and_RMSE_observed_only.pdf). The observed set changes with acquisition; mean curves reflect both prediction changes and changing composition. Total information is a sum of per-combination proxies, not joint mutual information.

[Full-panel overview B–H](virtual_cell/full_panel_B-H.pdf) evaluates the virtual cell beyond acquired combinations. Panel B covers all 4,136 measured pairs, including evaluation-only pairs. Its historical caption says “during acquisition”; this describes the training timeline, not an observed-only evaluation population. Do not present that panel as observed-only acquisition performance. Panel G uses the original Mann–Whitney DEG definition.

The former shared-4k figures remain in [the previous Git version](https://github.com/jingyuanhu01/scScale_manuscript/tree/5d74e41/figure_6/03_online_training/results) and `/n/lab_storage/rongma_lab/Lab/jingyuan/figure6_shared4k_20261211`. They are not mixed into this result folder. Original source paths and hashes for promoted panels are in [RESULT_SOURCES.json](../provenance/RESULT_SOURCES.json).
