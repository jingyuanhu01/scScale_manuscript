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

## Figure 3, S2, and S16–S18

[T-cell pipeline](figure_3_S2_S16_S18/README.md): Figure 3 panels B–E, S2 (BBP), S16 (task-metric summary), S17 (scVI), and S18 (pretrained scGPT). Full analysis code is organized in eleven stages, with a fast renderer using compact saved results.

The package has four folders: `analysis/`, `data/`, `final/`, and `scripts/`. Numbered analysis filenames preserve the eleven-stage order described in the [T-cell README](figure_3_S2_S16_S18/README.md).

```sh
python figure_3_S2_S16_S18/scripts/render.py
python figure_3_S2_S16_S18/scripts/verify.py
```

[Final figures](figure_3_S2_S16_S18/final/) · [Measured rendering time](figure_3_S2_S16_S18/render_receipt.json)

## Figure 4 and S19

[Figure 4 panels](figure_4_S19/results/figures/) · [Figure S19](figure_4_S19/results/figures/FigureS19.pdf) · [Raw counts and data splits](figure_4_S19/UPSTREAM.md#1-prepare-the-data-before-training)

[Cell-to-text pipeline](figure_4_S19/README.md) · [Pretraining, alignment and LoRA](figure_4_S19/UPSTREAM.md)

```sh
python figure_4_S19/render.py
python figure_4_S19/verify.py
```

## Figure S20

[Figure S20 PDF](figure_S20/results/figures/FigureS20.pdf) · [PNG](figure_S20/results/figures/FigureS20.png)

[Cell2Sentence scaling and scGPT–Mistral confusion matrices](figure_S20/README.md)

## Figure 6 and S21: virtual cell

[Pipeline and commands](figure_6_S21/README.md) · [Figures](figure_6_S21/results/figures/) · [Supplementary figures](figure_6_S21/results/supplementary_figures/)

PRnet and STATE: acquisition-law fitting, pilot burn-in, and online training with IMS, Random, BADGE and frozen ITERPERT.

## Figure 5: SLE minimum-budget design

[Analysis, inputs and panel provenance](figure_5/README.md) · [Original Figure 5](figure_5/scinfodesign/outputs/328_sle_single_page_layout/figures/F5_SLE_updated.pdf)

For Figure 5 and S3, use a dedicated Python 3.10 environment and install their package-specific dependencies; the repository-root requirements serve the other figures.

```sh
python -m pip install -r figure_5/requirements.txt -r figure_S3/requirements.txt
python figure_5/verify.py
python figure_5/render.py compose --out figure_5/build/composed
python figure_5/render.py redraw --out figure_5/build/redrawn
```

`compose` assembles the archived panels; `redraw` regenerates A–G from included frozen results. Both produce `F5_SLE_updated.pdf` and require pdfLaTeX. Use a new output directory for each run. Upstream analysis sources and instructions for restoring external raw-data inputs are included; raw-data reruns are outside the verified plotting workflow.

## Figure S3: measurement noise and UMI depth

[Analysis and commands](figure_S3/README.md) · [Original source blocks](figure_S3/reference/)

```sh
python figure_S3/verify.py
python figure_S3/render.py --out figure_S3/build/redrawn
```

Exports four PDF/PNG blocks covering A–H from compact saved inputs, without raw counts, GPU jobs or new fitting. Final page assembly is omitted. G retains its source layout; the manuscript rearranges its axes. [Local validation and software versions](F5_S3_VALIDATION.json) document the checks and rendering differences across environments.
