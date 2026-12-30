# Figure 4, S19 and S20

Figure 4 links the number of cells used to pretrain single-cell encoders to the information in generated descriptions and balanced prediction accuracy. Figure S19 combines both DOGMA-seq scaling experiments in one 32-panel figure. A varies pretraining cell count. B varies RNA depth at 222,000 cells.

## Published results

[Figure 4C](results/figures/Figure4C.pdf) · [4D–G](results/figures/Figure4DEFG.pdf) · [Figure S19](results/figures/FigureS19.pdf) · [Figure S20](results/figures/FigureS20.pdf)

[Start from raw counts and prepare splits](UPSTREAM.md#1-prepare-the-data-before-training) or [browse the PDF and PNG exports](results/figures/).

## Reproduce the plots

Run from this directory with Python 3.10 or newer. The compact plotting path uses only the files in `data/`. It needs no network access, weights, GPU, or training environment.

```sh
python -m pip install -r requirements.txt
python render.py
python verify.py
```

The default command writes Figure 4C, combined 4D–G, S19 and S20 to `final/`. Select individual outputs with `maps`, `scaling`, `supplement` or `s20`. The framework and example scripts remain available separately through `python render.py framework examples_panel`.

| Output | Content | Source |
|---|---|---|
| 4A (optional) | Cell-to-text framework | [framework.py](scripts/framework.py) |
| 4B (optional) | Two selected examples from scGPT and Mistral | [examples_panel.py](scripts/examples_panel.py) |
| 4C | UMAPs at 4,440 and 12.8M cells | [maps.py](scripts/maps.py) |
| 4D | Information score by encoder and language model | [scaling.py](scripts/scaling.py) |
| 4E | scGPT balanced accuracy for cell type, tissue and sample disease | [scaling.py](scripts/scaling.py) |
| 4F and 4G | Fitted information ceiling and pretraining cells at 95% of that ceiling | [scaling.py](scripts/scaling.py) |
| S19 | Cell count and RNA depth, matched vertical limits by task | [supplement.py](scripts/supplement.py) |
| S20 | Cell2Sentence scaling and scGPT–Mistral confusion matrices | [s20.py](scripts/s20.py) |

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
* S19 evaluates PCA, scVI, scGPT and Geneformer on protein, chromatin, cell type and stimulation. The cell-count analysis uses the scScale logarithmic cell law for all 16 method–target combinations (672 measurements, 2,220 to 12.8M cells). The RNA-depth analysis uses the anchored scScale effective model with inverse-variance weighting at seven depths, 336 observations total. The UMI curves extend to zero, below the measured range. Some observed downturns are not captured by monotone fits. The historical pretraining runs and the later encoder recovery for Figure 4 can differ in floating-point precision and fitted weights.

### S19A fitting and interpretation

[The fit](scripts/r/cell.R) uses `scscale_empirical_fit(axis="cell", weighting="equal")` from [scScale](scripts/r/empirical-fit.R). The model is $I(N)=I_\infty-C\log(1+B/N)$, where the package coefficient $B$ corresponds to $A$ in the manuscript. Each of 14 sizes contributes the mean of three seeds with equal weight. The plotted points retain all seeds. The 400 predictions per curve span the measured range. The [parameter table](data/pretraining_cell_scaling_parameters.csv) reports level-mean and replicate R², RMSE and boundary diagnostics.

This revision replaces the earlier free-exponent power fit in S19A. The measured scores and S19B fits are unchanged. The separate eight-size historical script outside `cell_extension_12800k` is not used for S19. The scVI cell-type fit reaches the lower bound on B and is close to the inverse-N limit. Its level-mean R² is about 0.015. Do not interpret its individual C and B estimates or infer a consistent gain for that target. PCA stimulation is nearly flat.

## Training and generation source

See [the upstream guide](UPSTREAM.md) for stage order, dependencies, commands and required external assets. The stage driver rebuilds the nested training sets, split assignments, checkpoint inventories and asset manifests. It prints commands by default. Only the plotting and numerical refitting paths are self-contained. Raw profiles, individual conversations, checkpoints, model weights, GPU launch controllers and environments are excluded. [Source checksums](sources.tsv) describe the originals before path substitution and packaging. Use the included artifact checksums to check the distributed files.

## Figure S20

**A.** Cell2Sentence with Pythia-160M. Each dot shows one subsampling replicate at its training cell count or measured median RNA UMI. The 93 archived runs give 60 points on the left and 39 on the right. Both plots include the same six full-size, full-depth runs. Overlapping dots share coordinates. The two archived logarithmic fits reach their parameter search boundaries. Use them as descriptive curves within the observed range.

**B.** The original reference and generated descriptions for one selected cell.

**C.** Cell type, tissue and sample disease predictions from scGPT + Mistral 7B on the same 10,000 test cells at each size. Each row is normalized over all predictions for that reference label, pooled across three seeds. Each task displays the eight most frequent labels, using identical ordering across sizes. Other includes all remaining and unparsed predictions. Values are percentages rounded independently. SLE denotes systemic lupus erythematosus. Values below 0.5% are unlabeled.

The bundled aggregate counts include every reference label (160 cell types, 137 tissues, 43 sample disease labels). To rebuild them from the upstream Figure 4 run, use `python scripts/aggregate_s20.py /path/to/accuracy_ceiling/counts.jsonl`. This checks each selected seed and task against the Figure 4 accuracy table. No individual predictions are included.
