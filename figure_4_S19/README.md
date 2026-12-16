# Figure 4 and Figure S19

Figure 4 links the number of cells used to pretrain single-cell encoders to the information in generated descriptions and balanced prediction accuracy. Figure S19 combines both DOGMA-seq scaling experiments in one 32-panel figure. A varies pretraining cell count. B varies RNA depth at 222,000 cells.

## Published results

[Figure 4A](results/figures/Figure4A.pdf) · [4B](results/figures/Figure4B.pdf) · [4C](results/figures/Figure4C.pdf) · [4D–G](results/figures/Figure4DEFG.pdf) · [Figure S19](results/figures/FigureS19.pdf) · [Figure S20](../figure_S20/results/figures/FigureS20.pdf)

[Start from raw counts and prepare splits](UPSTREAM.md#1-prepare-the-data-before-training) or [browse all Figure 4 and S19 files](results/figures/).

## Reproduce the plots

Run from this directory with Python 3.10 or newer. The compact plotting path uses only the files in `data/`. It needs no network access, weights, GPU, or training environment.

```sh
python -m pip install -r requirements.txt
python render.py
python verify.py
```

For S19 alone use `python render.py supplement`. Other selectors are `framework`, `examples_panel`, `maps`, and `scaling`. The scripts write PDF, SVG and PNG files in `final/`. The assembled quantitative rows are Figure4DEFG.pdf. The publication layout can use the individual exports.

| Output | Content | Source |
|---|---|---|
| 4A | Cell-to-text framework | [framework.py](scripts/framework.py) |
| 4B | Two selected examples from scGPT and Mistral | [examples_panel.py](scripts/examples_panel.py) |
| 4C | UMAPs at 4,440 and 12.8M cells | [maps.py](scripts/maps.py) |
| 4D | Information score by encoder and language model | [scaling.py](scripts/scaling.py) |
| 4E | scGPT balanced accuracy for cell type, tissue and sample disease | [scaling.py](scripts/scaling.py) |
| 4F and 4G | Fitted information ceiling and pretraining cells at 95% of that ceiling | [scaling.py](scripts/scaling.py) |
| S19 | Cell count and RNA depth, matched vertical limits by task | [supplement.py](scripts/supplement.py) |

### Refit from measurements

R 4.4.3 was used for the numerical checks. The relevant model functions are included under `scripts/r/`. The reference CSVs remain unchanged.

```sh
Rscript refit.R
python verify.py --refit
FIG4_TABLES=refit python render.py scaling supplement
```

The last command writes plots from the new fits. Run `python render.py` to restore the reference versions. Optimization may vary by platform. The check compares curve values, estimated ceilings and the 95% sample sizes with the bundled references.

### Reading the figures

* Each of 15 encoder–generator pairs has 14 pretraining sizes and three seeds. All 630 measurements per task use the same 10,000 test cells. The generated text is the original adapter and LoRA model's full response to the three-field prompt. Disease is a sample annotation.
* C uses seed 0. The first row uses separate native scGPT projections. The two text rows share a MiniLM UMAP fitted on distinct sentences. Marker area increases with multiplicity. Colors group 160 cell types into nine display families. The star tracks a CD8-positive, alpha-beta cytotoxic T cell from blood with sample annotation post-COVID-19 disorder. The example was selected near the group's median in the large native UMAP. The maps file contains only plot coordinates, display categories, indices and the highlighted row. No row-to-donor lookup is supplied.
* D uses the rank-12 spectral overlap of centered MiniLM representations. It is an information proxy. E averages recall over 160, 137 and 43 reference labels. The dashed lines are 100 divided by the number of labels, in percent. The three y ranges differ. Points show seed measurements. Solid lines use equal weight per pretraining size.
* D–G use I(n) = I∞ − C log(1 + B/n). The estimated ceiling is a model asymptote. The 95% crossing is B / expm1(0.05 I∞ / C). The logarithmic axis in G starts at 40,000 cells.
* S19 evaluates PCA, scVI, scGPT and Geneformer on protein, chromatin, cell type and stimulation. The cell-count analysis fits a saturating power law to 672 seed-level points, spanning 2,220 to 12.8M cells. The RNA-depth analysis uses the anchored scScale effective model with inverse-variance weighting at seven depths, 336 observations total. The UMI curves extend to zero, below the measured range. Some observed downturns are not captured by monotone fits. The historical pretraining runs and the later encoder recovery for Figure 4 can differ in floating-point precision and fitted weights.

## Training and generation source

See [the upstream guide](UPSTREAM.md) for stage order, dependencies, commands and required external assets. The stage driver rebuilds the nested training sets, split assignments, checkpoint inventories and asset manifests. It prints commands by default. Only the plotting and numerical refitting paths are self-contained. Raw profiles, individual conversations, checkpoints, model weights, GPU launch controllers and environments are excluded. [Source checksums](sources.tsv) describe the originals before path substitution and packaging. Use the included artifact checksums to check the distributed files.
