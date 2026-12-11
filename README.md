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

[Minimal rebuild and saved results](figure_6/README.md): public Tahoe download and fixed preprocessing, then acquisition-law fitting, pilot burn-in, and online training. The manuscript protocol uses a shared 4,000-cell warm-up followed by 496,000 policy-selected cells; later zero-warm-up results are retained separately.

```sh
python figure_6/rebuild.py verify
python figure_6/rebuild.py download --dry-run
```

Use the [stage commands](figure_6/README.md#commands) to rebuild. Raw data and model checkpoints remain outside Git. The cleanup passed static, import and synthetic checks without rerunning experiments; [validation and boundaries](figure_6/README.md#validation-and-boundaries) describe what remains unverified. Historical exploration is preserved in Git history and durable lab storage.
