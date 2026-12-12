# Figure 6 Methods review

Reviewed the latest local manuscript, `CELL_Scaling_law-6.pdf` (Methods pp. 41–43; Figure 6 and S22 legends; Tables S7–S8), against the finalized Figure 6 package. The matching LaTeX is `CELL_Scaling_law-4/article-template.tex`. This is a review and proposed wording, not an edit to the manuscript.

## Required corrections

1. **Acquisition budget and candidate count (p. 42, lines 1347–1348).** Replace the shared-4k/496k sentence with: “Starting from the pilot-trained checkpoint, each method acquired 500,000 additional cells from a fixed catalog of 4,788 candidate batches.” The current catalog contains 4,788 unique entries, not 4,789. Pilot training remains 153,338 cells and is separate from this budget.

2. **Frozen IterPert initialization (p. 43, lines 1373–1374).** Replace “computed after the shared initial acquisition” with “computed from the pilot-trained model and held fixed during acquisition.”

3. **Growth rate (Methods and Figure 6B legend).** Add: “For each seed, information growth rates were estimated by local quadratic regression with tricube weights and a 50,000-cell half-window, evaluated every 1,000 added cells. Derivatives were averaged across three computational seeds and expressed as information-score gain per 10,000 added cells. Growth rates are displayed over 0–100,000 added cells; information and RMSE curves span 0–500,000 cells.” Information and RMSE seed curves are linearly interpolated to a common budget grid before averaging. The displayed range changes neither the derivative estimator nor the saved full-range values.

4. **Panel E is within-group RMSE, not additive “RMSE contributions.”** Use: “PRnet–IMS RMSE within each of four groups defined by treated-pilot membership, with the overall RMSE.” Panel D is the additive decomposition: each group's mean information gain is weighted by its share of the 4,136 pairs. Group sizes are 144, 232, 1,440 and 2,320. For an individual seed, overall RMSE is the square root of the group-size-weighted squared group RMSEs; the displayed curves then average per-seed metrics.

5. **Specify models and exposure definitions in the legends.** D/E/H use PRnet–IMS; G uses STATE. D/E groups are fixed by treated-pilot membership, not by whether an identity has ever been seen. PRnet pilot controls cover 20 lines, whereas pilot treatment covers four. H uses adaptation exposure, including controls; it does not establish exclusion from upstream pretraining. H displays the same 20×20 subset, selected by exposure rather than error, at all three budgets. Its values are means of per-pair RMSE over seeds, with linear interpolation between completed-batch checkpoints when needed.

6. **Define F and G in Methods.** F uses the first completed acquisition batch reaching information score 0.1, with mean ± sample SD across three seeds; it does not interpolate threshold crossings. For G, add: “Differential expression was assessed over 1,977 genes using two-sided asymptotic Mann–Whitney tests with tie and continuity corrections, Benjamini–Hochberg q<0.05, and absolute mean log-expression difference ≥0.1. We compared 128 generated cells or the first min(128, available) fixed held-out measured cells with 750 matched query controls. Precision was the intersection of predicted and measured significant genes divided by the number of predicted significant genes. We averaged paired differences from same-seed Random across a common finite-pair set and reported mean ± sample SD across three seeds in percentage points.” No top-k or sign-concordance filter is used. Between completed batches, per-pair precision is linearly interpolated to the displayed budget.

## Reproducibility details to add briefly

- **STATE pilot training:** the recorded final checkpoint is epoch 428, using Adam at 1e-4; PRnet is epoch 100 with the existing schedule. The cleaned rebuild uses these recorded stopping epochs. Three seeds describe online computational repeats from a shared pilot checkpoint per architecture, not three independently fitted pilots.
- **Preprocessing:** state that raw counts undergo deterministic binomial thinning toward a median depth of 1,000 UMIs within the recorded groups, followed by library-size normalization to 10,000 and log1p on the fixed 1,977-gene panel. Drug features use radius-2, 2,048-bit Morgan fingerprints, a fixed 32-dimensional projection and unit normalization. The frozen SE encoder and fixed gene/chemical bases are upstream assets; identity holdout refers to adaptation, not all upstream fitting/pretraining. Exact grouping, gene lists, bases and seeds remain in the public code/configuration.
- **Acquisition-law calibration:** clarify that the frozen policy was calibrated using PRnet and reused for both architectures. The fit uses 12 pilot initializations and 384 calibration trajectories, with the cumulative 8,000-cell endpoints for coverage/similarity calibration. Figure S22E shows descriptive group-specific round-10 regressions, not the final jointly fitted shared beta coefficients; state this in its legend.

The existing fitted parameter values, pilot/pool/evaluation sizes, model architecture table, 80 updates per 1,000 acquired cells and online learning rate agree with the retained configuration. Figure S22 is already the correct number in the latest PDF. No training or inference rerun is needed for these documentation corrections.

## Evidence in this package

- `config/protocol.json`, `batch_catalog.csv`, `PARAMETERS.json`, `SPLIT_MANIFEST.json`
- `pipeline/02_prepare.py`, `04_fit.py`, `05_plan.py`, `06_pilot_burnin.py`, `08_generate_results.py`, `figure6_plots.py`
- `results/virtual_cell/panel_C/audit.json`, `panel_D/audit.json`, `panel_E/audit.json`, `panel_H/audit.json`
- `results/virtual_cell/panel_G/SETUP.json`, `COMPLETE.json`
- `provenance/FIGURE_INPUTS.json`
