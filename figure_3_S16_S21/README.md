# Figure 3 and S16–S21

Generate **only the seven final figures** from compact saved plotting data:

```sh
python -m pip install -r figure_3_S16_S21/requirements.txt
python figure_3_S16_S21/render.py
```

The output is `output/Figure3.pdf` and `output/FigureS16.pdf` through `FigureS21.pdf`. No raw-data download, scScale refit, UMAP calculation, scVI loading, or training occurs in this fast path. Use `--png` only when PNG review copies are wanted, or `--figure 3`, `--figure S16-S20`, or `--figure S21` to render a subset.

Figure 3 is assembled directly in code, including its schematic. Its panel layout is a reproducible reconstruction, not a pixel-identical copy of the manually typeset manuscript. The final rank-one pseudotime fit is used in panel B; the main network uses the saved 0.20 edge threshold. S21 preserves its separate 0.25 decoded-network threshold.

## Full analysis code

The nine stage folders also retain the original analysis code, as requested. Plot-only duplicates, alternative styling notebooks, diagnostics, and unrelated result exports have been removed. Shared helpers are stored once; the optional analysis-layout utility restores them to their original locations.

| Stage | Analysis source | Final figure |
|---|---|---|
| [01. Download data](01_download_data/README.md) | Downloads and matrix/cohort preparation | Shared inputs |
| [02. Scaling law fits](02_scaling_law_fits/README.md) | Molecular views and scScale fits, including rank-one pseudotime | 3B |
| [03. Clustering analysis](03_clustering_analysis/README.md) | Clustering representations, snapshots, separation, ARI | 3C; S16–S17 |
| [04. Trajectory analysis](04_trajectory_analysis/README.md) | Native pseudotime and Slingshot snapshots | 3C; S19 |
| [05. Network analysis](05_network_analysis/README.md) | Native network representations, snapshots, Jaccard | 3C; S20 |
| [06. DEG analysis](06_deg_analysis/README.md) | Paired-donor limma-voom detection and marker analyses | 3D; S18 |
| [07. Pathway analysis](07_pathway_analysis/README.md) | Pseudobulk edgeR/fgsea and recovery probabilities | 3E |
| [08. Additional task-specific metrics](08_additional_task_metrics/README.md) | The 56 metrics underlying five supplements | S16–S20 |
| [09. scVI companion](09_scvi_companion/README.md) | Preparation, training, extraction, evaluation, fitting | S21 |

`code/` is the full-analysis source; `plot_data/` is the minimal saved input to the fast renderer. These are different routes. Recomputing the analyses from raw counts, especially scVI training, is not the timed fast path and may take substantially longer.

The original scripts have historical paths and prerequisites. To inspect or adapt them in their original layout, use a **new** destination:

```sh
python figure_3_S16_S21/prepare_analysis.py --destination /path/to/new/tcell_analysis
```

This only copies code/configuration files and rewrites the historical root paths. It does not run code, download raw inputs, install environments, or submit jobs. Follow [DATA.md](DATA.md) for the omitted inputs and analysis order. After completing analyses in that layout, `export_plot_data.py --source-root /path/to/tcell_analysis` refreshes the compact plotting inputs; it is not part of normal figure rendering.

## Checks and provenance

```sh
python figure_3_S16_S21/verify.py
```

[ANALYSIS_SOURCES.tsv](ANALYSIS_SOURCES.tsv) records source paths, hashes and the small final-output changes. [PLOT_DATA.json](PLOT_DATA.json) records the source hashes and the 36 retained plotting tables. [render_receipt.json](render_receipt.json) gives the measured PDF-only rendering time; [validation.json](validation.json) gives package and figure checks. The full raw-data analyses were not rerun during minimization.

Only final PDFs are stored. Raw counts, intermediate matrices, model checkpoints, training exports, review plots, and duplicate PNGs remain outside the upload package. The previous larger bundle is archived outside the repository.
