# scScale manuscript

Reproduce Figure S1, Figure 2 (B–H), and Figures S4–S15 with [scScale](https://github.com/ChesleaZ/scScale).

## Install

```sh
pip install -r requirements.txt
Rscript figure_2_S4_S15/01_download_install/install.R
```

## Reproduce

```sh
# S1: refit and plot from the included intermediate data
python figure_S1/03_plot.py

# Figure 2 and S4–S15: independent fits, then final plots
Rscript figure_2_S4_S15/04_fit_models/run.R
python figure_2_S4_S15/05_generate_plots/run.py
```

[Pipeline and outputs](figure_2_S4_S15/README.md) · [S1 sampling settings](figure_S1/intermediate/methods.json) · [Validation](figure_2_S4_S15/validation/publication.json)

[Downsample replicates](figure_2_S4_S15/02_downsample_replicates/README.md) · [Generate representations](figure_2_S4_S15/03_generate_representations/README.md)

Final plots (PNG/PDF): [Figure S1](figure_S1/output/) · [Figure 2](figure_2_S4_S15/output/Figure2/) · [Figures S4–S15](figure_2_S4_S15/output/Supplementary/).

## Figure 3 and S16–S21

[T-cell pipeline](figure_3_S16_S21/README.md): full analysis code in nine stages, plus a fast renderer that writes only Figure 3 and S16–S21 from compact saved plotting data.

1. [Download data](figure_3_S16_S21/01_download_data/README.md)
2. [Scaling law fits](figure_3_S16_S21/02_scaling_law_fits/README.md)
3. [Clustering analysis](figure_3_S16_S21/03_clustering_analysis/README.md)
4. [Trajectory analysis](figure_3_S16_S21/04_trajectory_analysis/README.md)
5. [Network analysis](figure_3_S16_S21/05_network_analysis/README.md)
6. [DEG analysis](figure_3_S16_S21/06_deg_analysis/README.md)
7. [Pathway analysis](figure_3_S16_S21/07_pathway_analysis/README.md)
8. [Additional task-specific metrics](figure_3_S16_S21/08_additional_task_metrics/README.md)
9. [scVI companion](figure_3_S16_S21/09_scvi_companion/README.md)

```sh
python figure_3_S16_S21/render.py
python figure_3_S16_S21/verify.py
```

[Final figures](figure_3_S16_S21/output/) · [Measured rendering time](figure_3_S16_S21/render_receipt.json)
