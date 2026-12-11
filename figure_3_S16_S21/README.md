# Figure 3 and S16–S21

Generate **only the final panels and supplementary figures** from compact saved plotting data:

```sh
python -m pip install -r figure_3_S16_S21/requirements.txt
python figure_3_S16_S21/scripts/render.py
```

The output is `final/Figure3B.pdf` through `Figure3E.pdf` and the consolidated `final/FigureS16.pdf` and scVI `final/FigureS21.pdf`, plus the pretrained scGPT comparison `final/FigureS21_scGPT.pdf`. No raw-data download, scScale refit, UMAP calculation, scVI loading, or training occurs in this fast path. Use `--png` only when PNG review copies are wanted, or `--figure 3`, `--figure S16`, `--figure S21`, or `--figure scGPT` to render a subset.

Figure 3 panels B–E are exported separately for assembly with your manual panel A. The final rank-one pseudotime fit is used in panel B; the main network uses the saved 0.20 edge threshold. Both model companions use a 0.20 decoded-network display threshold with continuous edge opacity.

## Structure

```text
figure_3_S16_S21/
  analysis/       Full analysis scripts and configuration; numbered 01–10
  data/           Compact saved plotting tables; same stage prefixes
  final/          Figure3B–E.pdf, FigureS16.pdf, FigureS21.pdf, FigureS21_scGPT.pdf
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

All retained full-analysis code is in `analysis/`, with its stage number at the beginning of each filename. `ANALYSIS_SOURCES.tsv` maps each file to its original location. Use the restoration utility before running the original scripts, because their imports and paths follow that historical layout.

The original scripts have historical paths and prerequisites. To inspect or adapt them in their original layout, use a **new** destination:

```sh
python figure_3_S16_S21/scripts/prepare_analysis.py --destination /path/to/new/tcell_analysis
```

This only copies code/configuration files and rewrites the historical root paths. It does not run code, download raw inputs, install environments, or submit jobs. Follow [DATA.md](DATA.md) for the omitted inputs and analysis order. After completing analyses in that layout, `scripts/export_plot_data.py --source-root /path/to/tcell_analysis` refreshes the compact plotting inputs; it is not part of normal figure rendering.

## Checks and provenance

```sh
python figure_3_S16_S21/scripts/verify.py
```

[ANALYSIS_SOURCES.tsv](ANALYSIS_SOURCES.tsv) records source paths, hashes and the small final-output changes. [PLOT_DATA.json](PLOT_DATA.json) records the source hashes and the 46 retained plotting tables. [render_receipt.json](render_receipt.json) gives the measured PDF-only rendering time; [validation.json](validation.json) gives package and figure checks. The full raw-data analyses were not rerun during minimization.

Only final PDFs are stored. Raw counts, intermediate matrices, model checkpoints, training exports, review plots, and duplicate PNGs remain outside the upload package. The previous larger bundle is archived outside the repository.

## Consolidated task-metric figure

Figure S16 now replaces the former Figures S16–S20: five task rows and four metrics per row (20 panels). The scVI figure keeps its existing S21 label pending manuscript-wide renumbering. All 56 metrics remain in the source tables; `scripts/plot_metrics.py` records the displayed selection.

**Suggested caption.** Relationship between global RNA information and downstream task performance. Rows show clustering, cell-type separation, differential expression, trajectory, and coexpression-network preservation. Each point is a saved depth-level summary; lines connect increasing sequencing depths. The horizontal axis is median UMI/cell. Global RNA information (red solid circles) and each task metric (dark dashed squares) are independently min–max normalized across the matching depth design to the range 0–1. For DPT NRMSE, the task metric is first transformed to 2 − NRMSE, then min–max normalized; the shift alone does not place the raw values in 0–1. Annotations report Pearson correlation between global RNA information and the oriented task metric across depths, not independent biological replicates. Clustering ARI, cell-type purity, clustering representation information, all four trajectory metrics, all-edge correlation, and top-edge overlap use the current 12-depth design; the other metrics use the earlier 14-depth design. Selection emphasizes complementary task properties rather than correlation strength. No analyses were rerun.

## scVI companion layout

S21 omits the workflow schematic and DEG/separation displays. The top row shows only scVI representation information in nats versus median HVG UMI per cell; the red global-RNA overlay and its extra axis are removed. The three task rows show clustering, trajectory, and decoded coexpression networks. All three recovery curves use the full-depth scVI scaling view from the same training seed: ARI compares model-derived cluster assignments, Spearman correlation compares model-derived pseudotime, and network recovery compares the top 10,000 absolute-correlation edges. Each reaches 1 at full depth by construction. Training seeds are averaged within each thinning replicate; error bars are the standard deviation across thinning replicates. The recovery x-axis uses the saved global RNA information divided by its value at the highest depth. All three curves measure within-model recovery. Network overlap is not Jaccard. `analysis/09_13_companion_network.py` computes this update entirely from saved features, with no model training. [SCVI_NETWORK_PROVENANCE.json](SCVI_NETWORK_PROVENANCE.json) records the reference and display settings.

## Pretrained scGPT comparison

`final/FigureS21_scGPT.pdf` uses the same layout as the preserved scVI `FigureS21.pdf`; all three scGPT recovery curves use its own full-depth outputs as reference. Render it with `python figure_3_S16_S21/scripts/render.py --figure scGPT`. Full inference/evaluation code has the `10_scgpt_` filename prefix in `analysis/`; compact display data has prefix `10_`.

One official human scGPT checkpoint stays frozen across all 43 input views: no training or fine-tuning. Cell embeddings use official 51-bin nonzero-token input, CLS pooling, and L2 normalization. Latent information uses a 30-dimensional subspace of the 512-dimensional embeddings. ARI and pseudotime Spearman correlation use the cluster assignments and pseudotime of the full-depth scGPT scaling view (`umi_12_rep_01`) as reference. All three recovery curves reach 1 at full depth by construction. Network overlap compares the strongest 10,000 absolute-correlation edges with the full-depth scGPT scaling view (`umi_12_rep_01`), using 1,688 native genes. The full-depth overlap is 1 by construction; this measures within-model recovery, not count-network preservation. Both companions now use their own full-depth network as the recovery reference. scVI retains its 2,000-gene native network and 100-gene display panel; scGPT uses 1,688 mapped native genes and 97 display genes. Network snapshots retain 97 of the original 100 network genes. The scGPT MVC decoder predicts binned values rather than scVI count rates, so its networks use those predicted values directly. Three cells with no mapped counts retain CLS-only inputs. Panel A shows model representation information alone on a single y-axis. Display labels, depth views, MI estimator, and scaling-fit settings are otherwise matched. The scGPT network display uses the separate visualization rule below. Error bars reflect thinning replicates, not training seeds. The legacy scScale API is pinned to revision `bde8995fa3e4c7435eeb0fc828fdd0af275dd638` of https://github.com/ChesleaZ/scScale; `09_contract.R` checks its estimator against the original saved results before information fitting.

[SCGPT_PROVENANCE.json](SCGPT_PROVENANCE.json) records the checkpoint hash, mapping exclusions, fixed inference configuration, input hashes, and completed validation. The source experiments retain the earlier count-reference recovery results separately, plus scVI network metrics recalculated against counts on the shared gene set. The network-information asymptote reaches the configured fitting ceiling and is not identified over the observed depths; curves are shown only within that depth range. The pretrained model may have seen this public dataset during pretraining; this is a data-quality comparison, not an independent pretraining-data exclusion claim.

### scGPT network display

The scGPT snapshots use a fixed absolute-correlation cutoff (|r| ≥ 0.20) at all four depths. Green/red encode positive/negative correlations; opacity increases continuously from 0.15 at the cutoff to 0.85 at |r| = 1 using the same scale across panels. Node positions and modules are fixed. This display threshold does not enter the top-10,000-edge recovery calculation, which continues to use full-depth scGPT as reference.
