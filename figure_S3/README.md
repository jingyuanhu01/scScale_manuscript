# Figure S3 · Measurement noise and UMI depth shape cell-number scaling

This package preserves the analysis sources and frozen plotting inputs for Figure S3 in `CELL_Scaling_law (34).pdf`, pages 46–47. The manuscript SHA256 is `2cee3d0ae5ec3c21e2e9e604a0244053b6d2e068fc71d1d9056d957991da5a9d`. The full manuscript is not bundled.

## Redraw the panels

Copy `figure_S3/` into the manuscript repository root. From that root:

```sh
python3 figure_S3/verify.py
python -m pip install -r figure_S3/requirements.txt
python figure_S3/render.py --out figure_S3/build/redrawn
```

Choose a fresh output directory. No raw counts, GPU, model training, sampling, or new curve fitting is required. The renderer copies the frozen inputs into its output workspace before executing the four original drawing scripts. It exports PDF/PNG blocks `S3_ABC`, `S3_DEF`, `S3_G` and `S3_H`, plus SVG where supported. It does not assemble a manuscript page. The archived source block for G has six rows and three columns; the manuscript rearranges these axes into three rows and six columns. That publication layout is outside this package's reproduction scope.

| Panels | Original drawing script within `source/` | Frozen inputs |
| --- | --- | --- |
| A–C | `umi_DOGMA_dense_sensitivity_20261207_v1/joint_RMT_fit_v1/plot_candidate_K.py` | DOGMA stable-range learning curves; 12-depth estimates and bootstrap intervals; separate ceiling and K fits. Use its default nats mode, without `--bits`. |
| D–F | `manuscript_integration_20261207_approved_summary/plot_fig2_nats.py` | PBMC Gaussian-noise predictions, held-out estimates and training calibration. |
| G | `manuscript_integration_20261207_approved_summary/plot_fig3_nats.py` | The same three-factor predictions and estimates, re-expressed using six reference-component SNR coordinates. Components 4–6 add coordinates, not factors. |
| H | `sensitivity_illustration_20261207/plot.py` | Analytical illustration `I(n) = I_inf - K/n`; two specified K values. No empirical inputs. |

`reference/` contains the four original source-block PDFs. `SOURCE_MANIFEST.tsv` records every copied source/input/reference path and SHA256. The historical files named `Figure_S6_2` and `Figure_S6_3` are source blocks of the current Figure S3; those older names do not describe the current manuscript numbering. Gaussian result tables store information and K in bits; the selected publication scripts explicitly convert both back to nats. Do not replace these scripts with the older bits variants or the earlier two-panel DOGMA plot.

## Upstream analysis

The original Python analysis scripts and protocol/calibration files are retained under `source/`. They retain their original paths, seed rules, hashes and entry points. They are provenance sources, not a portable raw-data rerun command. They were not run while assembling this package.

- DOGMA: `prepare.py` and `common.py` prepare the fixed RNA/ADT inputs. `umi_practical_confirmation_20261207_v1/engine.py`, `screen.py`, `run_rep.py` and `analyze_dataset.py` define normalization, independent calibration, RNA-only stability screens, nested thinning, 80 repeats and depth-wise estimates. `umi_DOGMA_dense_sensitivity_20261207_v1/` preserves the added-depth thinning bridge and paired bootstrap analysis; its `joint_RMT_fit_v1/` preserves the separate depth-fit code and fit parameters selected by the final drawing script.
- PBMC: `real_gaussian_CA_20261205_v1/` preserves calibration, fixed train/test data preparation references, the 40-repeat controlled-noise experiment and analysis. `rmt_real_gaussian_prediction_20261206_v1/calibrate_train.py` and `predict.py` define training-only calibration and held-out predictions. The default renderer imports the prediction functions but does not run their analysis entry point.
- Full upstream reruns additionally require the original frozen prepared datasets, count matrices, repeat files and external inputs named by the protocols, data receipts and calibration records. `source/input_receipts/` includes the available original prepared-data receipts. Raw matrices, per-repeat results and large runtime directories are not bundled. Restore and verify these external inputs in a separate project copy before using upstream entry points; do not edit the preserved protocols to bypass hash checks.

The independent `verify.py` checks all packaged source identities, the 12-depth/80-repeat and 11-level/40-repeat designs, and recalculates all 396 stored RMT prediction values from their calibrated parameters. It does not certify raw-data reproduction. Local validation commands and environment versions are recorded outside the source tree in the delivery validation report.
