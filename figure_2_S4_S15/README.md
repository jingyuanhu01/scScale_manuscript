# Figure 2 and S4–S15

Run from the repository root:

```sh
Rscript figure_2_S4_S15/04_fit_models/run.R
python figure_2_S4_S15/05_generate_plots/run.py
```

The bundled score inputs are sufficient: no raw-data download, representation training, GPU, or lab filesystem is needed. Fitting uses R/scScale; plotting uses Python and R/ggplot2.

| Step | Procedure | This reproduction |
|---|---|---|
| 01 | Download data and install software | Install the pinned scScale version and plotting dependencies |
| 02 | Downsample and generate replicates | [Seeded sampling scripts](02_downsample_replicates/README.md) |
| 03 | Generate representations | [Runners for all 30 methods](03_generate_representations/README.md) |
| 04 | Fit models | Run `04_fit_models/run.R` |
| 05 | Generate plots | Run `05_generate_plots/run.py` |

Steps 02–03 include the original sampling and representation code, saved cell selections, and portable entry points. See [software setup](01_download_install/upstream/README.md) and [required input layout](upstream_sources/README.md). Raw matrices, embeddings, environments, and checkpoints are not bundled. Step 04 uses the frozen manuscript score inputs; new representations are not automatically rescored into those inputs.

## DOGMA cell types shared with Figure S19

The original Figure 2 and S19 scoring scripts read the same CellType matrix from `04_task_targets.rds`. The [shared helper](02_downsample_replicates/annotate_dogma.R) reproduces this one target in the common order. The compact Figure 2 fits above already contain the scores.

```sh
Rscript figure_2_S4_S15/02_downsample_replicates/annotate_dogma.R \
  /path/to/metadata.csv.gz \
  figure_2_S4_S15/02_downsample_replicates/dogma_ordered_cells.txt \
  /path/to/CellType.rds
```

Use a CSV with cell IDs in the first column and the original `seurat_clusters`, `RNA_snn_res.0.5` or `cell_type` column. The helper checks the order and identity of the original cluster assignments before mapping the 15 retained clusters to nine cell types. When labels are also present it checks that the two agree. The mapping was recovered from the saved 21,902-cell metadata. The earlier Seurat clustering script was unavailable. Cluster numbers from a fresh fit can have different meanings.

The original `label_subspace` function from `04_prepare_task_targets.R` centers the indicator matrix and uses QR decomposition to obtain eight columns for 21,524 cells. The resulting RDS contains `cells` and `targets$CellType`. Per-cell labels and clusters are external inputs.

## Models

The manuscript Equations 2–4 are fitted independently using scScale 0.2.1: cell number and batch number have three parameters, while UMI has four including D. Batch laws use scores calculated after participant-wise centering of the native RNA representations; ADT normalization is unchanged. Figure 2F retains the original fixed-batch cell-number observations.

S4–S12 reuse the Figure 2 fits. S13–S15 vary scoring dimension: PCA, scGPT, Geneformer and Autoencoder use 5/10/20/30/50; scVI uses 5/10. UMI/cell target ranks remain fixed; S15 varies RNA and ADT ranks together. No joint fit is used.

## Outputs

- `output/Figure2/`: plots B–H plus the separate H legend; 8 PNG/PDF pairs.
- `output/Supplementary/`: S4–S15; 12 PNG/PDF pairs named to match the manuscript TeX (see [filename map](05_generate_plots/supplementary_filenames.tsv)).
- `04_fit_models/results/` and `04_fit_models/supplementary/results/`: fitted models, coefficients and diagnostics.

Step 05 verifies input checksums, 473 fitted-score comparisons, convergence, and the output inventory. It writes `validation/latest.json`. Figure 2A is a manually assembled schematic and is not generated here. Other manuscript figures retain their original pipelines.

Points/error bars show means ± SD. UMI/cell plots mark the largest observed resource value and dash the upper extrapolation. Cell plots begin at 100 cells (Figure 2F: 500). Extrapolated ceilings may be weakly identified, and predictions below the observed range can be negative. Shape-parameter boundary diagnostics are retained; empirical scores are unchanged.

Tested with R 4.4.1, ggplot2 4.0.3, and the Python versions in `../requirements.txt`. The exact scScale commit is recorded in `scscale-version.txt`.
