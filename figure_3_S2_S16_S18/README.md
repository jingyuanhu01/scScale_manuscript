# Figure 3, S2, and S16–S18

Generate **only the final panels and supplementary figures** from compact saved plotting data:

```sh
python -m pip install -r figure_3_S2_S16_S18/requirements.txt
python figure_3_S2_S16_S18/scripts/render.py
```

The manuscript figure mapping is:

| Manuscript figure | Content | Existing output in `final/` | Render selection |
|---|---|---|---|
| Figure 3B–E | T-cell information scaling and task analysis | `Figure3B.pdf`–`Figure3E.pdf` | `--figure 3` |
| Figure S2 | BBP spectral analysis | `BBP.pdf` | `--figure BBP` |
| Figure S16 | Global RNA information and task metrics | `FigureS16.pdf` | `--figure S16` |
| Figure S17 | scVI companion | `FigureS21.pdf` | `--figure S21` |
| Figure S18 | Pretrained scGPT companion | `FigureS21_scGPT.pdf` | `--figure scGPT` |

Existing output filenames and command selections are retained for compatibility; `S21` in those names is a historical label, not the current manuscript number. No raw-data download, scScale refit, UMAP calculation, model loading, or training occurs in this fast path. Use `--png` only when PNG review copies are wanted.

Figure 3 panels B–E are exported separately for assembly with your manual panel A. The final rank-one pseudotime fit is used in panel B; the main network uses the saved 0.20 edge threshold. Both model companions use a 0.20 decoded-network display threshold with continuous edge opacity.

## Structure

```text
figure_3_S2_S16_S18/
  analysis/       Full analysis scripts and configuration; numbered 01–11
  data/           Compact saved plotting tables; same stage prefixes
  final/          Figure3B–E.pdf, FigureS16.pdf, FigureS21.pdf, FigureS21_scGPT.pdf, BBP.pdf
  scripts/        Rendering, export, restoration, and validation utilities
```

## Analysis order

01. Download data
02. Scaling law fits
03. Clustering analysis
04. Trajectory analysis
05. Network analysis
06. DEG analysis
07. Pathway analysis
08. Additional task-specific metrics
09. scVI companion
10. Pretrained scGPT companion
11. BBP spectral analysis

All retained full-analysis code is in `analysis/`, with its stage number at the beginning of each filename. `ANALYSIS_SOURCES.tsv` maps each file to its original location. Use the restoration utility before running the original scripts, because their imports and paths follow that historical layout.

The original scripts have historical paths and prerequisites. To inspect or adapt them in their original layout, use a **new** destination:

```sh
python figure_3_S2_S16_S18/scripts/prepare_analysis.py --destination /path/to/new/tcell_analysis
```

This only copies code/configuration files and rewrites the historical root paths. It does not run code, download raw inputs, install environments, or submit jobs. Follow [DATA.md](DATA.md) for the omitted inputs and analysis order. After completing analyses in that layout, `scripts/export_plot_data.py --source-root /path/to/tcell_analysis` refreshes the compact plotting inputs; it is not part of normal figure rendering.

## Checks and provenance

```sh
python figure_3_S2_S16_S18/scripts/verify.py
```

[ANALYSIS_SOURCES.tsv](ANALYSIS_SOURCES.tsv) records source paths, hashes and the small final-output changes. [PLOT_DATA.json](PLOT_DATA.json) records the source hashes and the 65 retained result and plotting tables. [render_receipt.json](render_receipt.json) gives the measured PDF-only rendering time; [validation.json](validation.json) gives package and figure checks. The full raw-data analyses were not rerun during minimization.

Only final PDFs are stored. Raw counts, intermediate matrices, model checkpoints, training exports, review plots, and duplicate PNGs remain outside the upload package. The previous larger bundle is archived outside the repository.

## Figure S16: task-metric summary

Figure S16 contains five task rows and four metrics per row (20 panels). All 56 metrics remain in the source tables; `scripts/plot_metrics.py` records the displayed selection.

**Suggested caption.** Relationship between global RNA information and downstream task performance. Rows show clustering, cell-type separation, differential expression, trajectory, and coexpression-network preservation. Each point is a saved depth-level summary; lines connect increasing sequencing depths. The horizontal axis is median UMI/cell. Global RNA information (red solid circles) and each task metric (dark dashed squares) are independently min–max normalized across the matching depth design to the range 0–1. For DPT NRMSE, the task metric is first transformed to 2 − NRMSE, then min–max normalized; the shift alone does not place the raw values in 0–1. Annotations report Pearson correlation between global RNA information and the oriented task metric across depths, not independent biological replicates. Clustering ARI, cell-type purity, clustering representation information, all four trajectory metrics, all-edge correlation, and top-edge overlap use the current 12-depth design; the other metrics use the earlier 14-depth design. Selection emphasizes complementary task properties rather than correlation strength. No analyses were rerun.

## Figures S17–S18: scVI and pretrained scGPT companions

Figure S17 is the scVI companion (`final/FigureS21.pdf`), and Figure S18 is the pretrained scGPT companion (`final/FigureS21_scGPT.pdf`). Render them with `--figure S21` and `--figure scGPT`, respectively. Full analysis code and compact plotting data use prefixes `09_` and `10_`, respectively. scGPT uses one frozen pretrained human checkpoint across all 43 views, with no training or fine-tuning.

Panel A shows model representation information alone versus median HVG UMI/cell. All three recovery metrics compare model-derived outputs with the same model's full-depth scaling view (`umi_12_rep_01`), matching training seeds for scVI. Full-depth recovery is 1 by construction; top-10,000-edge overlap is not Jaccard. Snapshot columns use the original input-RNA information levels, and trajectory colors show published activation pseudotime. Network displays use a fixed $|r|\geq0.20$ cutoff, with sign encoded by color and opacity increasing from 0.15 at the cutoff to 0.85 at $|r|=1$. This display cutoff does not affect recovery metrics. The top legend and bottom annotations are omitted.

scVI retains 2,000 native genes and 100 display genes; scGPT retains 1,688 mapped native genes and 97 display genes. scGPT networks use predicted expression bins, whereas scVI networks use decoded count rates. [SCVI_NETWORK_PROVENANCE.json](SCVI_NETWORK_PROVENANCE.json) and [SCGPT_PROVENANCE.json](SCGPT_PROVENANCE.json) record the reference, mapping, and inference settings. Earlier count-reference results remain in the source experiments. The scGPT network-information asymptote is not identified over the observed depths; curves are shown only within that range. Pretraining overlap with this public dataset is unknown.

**Manuscript sentence**

```latex
These information-scaling relationships were also observed using scVI-generated and pretrained scGPT representations (Figures~\ref{fig:supp-scvi} and~\ref{fig:supp-scgpt}).
```

**scVI caption**

```latex
\caption{\textbf{Information scaling and task recovery with scVI representations.}
(A) Representation information versus median UMI per cell for clustering, trajectory, coexpression networks, and the 30-dimensional latent subspace.
(B) Clustering ARI, pseudotime Spearman correlation, and top-10,000-edge overlap relative to full-depth scVI outputs, with snapshots at the indicated input-RNA information levels. Training seeds are averaged within each thinning replicate; error bars show standard deviations across thinning replicates. Trajectories are colored by published activation pseudotime. Network edges satisfy $|r|\geq0.20$, with color indicating sign and opacity increasing with $|r|$.}
\label{fig:supp-scvi}
```

**scGPT caption**

```latex
\caption{\textbf{Information scaling and task recovery with pretrained scGPT representations.}
(A) Representation information versus median UMI per cell for clustering, trajectory, coexpression networks, and the 30-dimensional latent subspace.
(B) Clustering ARI, pseudotime Spearman correlation, and top-10,000-edge overlap relative to full-depth scGPT outputs, with snapshots at the indicated input-RNA information levels. The pretrained model remains frozen across depths; error bars show standard deviations across thinning replicates. Trajectories are colored by published activation pseudotime. Network edges satisfy $|r|\geq0.20$, with color indicating sign and opacity increasing with $|r|$.}
\label{fig:supp-scgpt}
```

## Figure S2: BBP spectral analysis

`final/BBP.pdf` is Figure S2, the accepted five-panel BBP figure, copied unchanged from the final source revision. Reproduce only this figure with:

```sh
python figure_3_S2_S16_S18/scripts/render.py --figure BBP
```

The fast renderer reads saved spectra, MP fits, spike counts, detection frequencies, information curves and pathway results from `data/11_*`. It does not refit spectra, thresholds, smoothing curves, information scores or enrichment tests. Only one final PDF is retained; `--png` optionally produces a review image.

The 26 original calculation/assembly scripts are retained byte-for-byte under `analysis/11_bbp_*` and mapped back to their historical paths by `ANALYSIS_SOURCES.tsv`. These cover the full-depth spectrum and depth sweep, MP fits, conservative gap calibration, monotone emergence, conditional information and permutation baseline, loading-gene enrichment, and final assembly. Shared helper modules and combined calculation/plot scripts are retained where downstream calculations depend on them. Use the restoration utility and the prerequisites in [DATA.md](DATA.md) for full recomputation. [BBP_PROVENANCE.json](BBP_PROVENANCE.json) records the accepted source revision, original figure checksum, source measurements and numerical validation.

This analysis uses 5,868 cells, 2,000 frozen HVGs, and 136 matrices across 28 depths (five thinnings at each lower depth and one original 881-HVG-UMI endpoint). Calls use the conservative spectral-gap cutoff above the MP edge, even though the cutoff curve is hidden in panel B. Panel C shows fitted rank-detection frequencies; ranks are recalculated at each depth. The smoother count line in B is not exactly the sum of C between sampled points.

Panel D uses raw conditional information against a rank-8 full-depth RNA reference, together with the saved 100-permutation baseline. Query and reference share molecules, unlike the independent molecular views in the main Figure 3 information analysis. Transition markers are fitted 50% spectral-detection depths, with left censoring for early ranks. Panel E is signed top-loading-gene over-representation with detection-matched adjustment, not preranked GSEA. Monotone fits do not independently establish a sharp BBP threshold, and these measurements do not establish an information plateau.
