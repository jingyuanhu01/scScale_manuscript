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

[T-cell pipeline](figure_3_S16_S21/README.md): full analysis code in nine stages, plus a fast renderer that writes Figure 3 panels B–E, the consolidated S16 (replacing S16–S20), and the scVI S21 from compact saved plotting data.

The package has four folders: `analysis/`, `data/`, `final/`, and `scripts/`. Numbered analysis filenames preserve the nine-stage order described in the [T-cell README](figure_3_S16_S21/README.md).

```sh
python figure_3_S16_S21/scripts/render.py
python figure_3_S16_S21/scripts/verify.py
```

[Final figures](figure_3_S16_S21/final/) · [Measured rendering time](figure_3_S16_S21/render_receipt.json)

## Figure 6: virtual cell

[Code structure and rebuild](figure_6/README.md) · [All saved results](figure_6/results/README.md)

The main result uses **zero shared warm-up and 500,000 policy-selected cells**, after burn-in on the fixed 153,338-cell pilot. The pipeline comprises public-data preparation, acquisition-law fitting, pilot burn-in, and online training. All results are in `figure_6/results/`; observed-only acquisition results and full-panel virtual-cell evaluations have separate, clearly labeled subfolders.

```sh
python figure_6/rebuild.py verify
python figure_6/rebuild.py download --dry-run
```

See the [stage commands](figure_6/README.md#commands) and [validation boundaries](figure_6/README.md#validation-and-boundaries). Raw data and model checkpoints remain outside Git. No experiments were rerun during cleanup. The former shared-4k version is retained in Git history and durable lab storage.
