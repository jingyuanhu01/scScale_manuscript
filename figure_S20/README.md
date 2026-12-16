# Figure S20

[PDF](results/figures/FigureS20.pdf) · [PNG](results/figures/FigureS20.png)

Run `python figure_S20/render.py` from the manuscript repository with NumPy and Matplotlib. The script writes a PDF, SVG and PNG to `figure_S20/final/`.

**A.** Cell2Sentence with Pythia-160M. Each dot shows one subsampling replicate at its training cell count or measured median RNA UMI. The 93 archived runs give 60 points on the left and 39 on the right. Both plots include the same six full-size, full-depth runs. Overlapping dots share coordinates. The two archived logarithmic fits reach their parameter search boundaries. Use them as descriptive curves within the observed range.

**B.** The original reference and generated descriptions for one selected cell.

**C.** Cell type, tissue and sample disease predictions from scGPT + Mistral 7B on the same 10,000 test cells at each size. Each row is normalized over all predictions for that reference label, pooled across three seeds. Each task displays the eight most frequent labels, using identical ordering across sizes. Other includes all remaining and unparsed predictions. Values are percentages rounded independently. SLE denotes systemic lupus erythematosus. Values below 0.5% are unlabeled.

The bundled aggregate counts include every reference label (160 cell types, 137 tissues, 43 sample disease labels). To rebuild them from the upstream Figure 4 run, use `python figure_S20/aggregate.py /path/to/accuracy_ceiling/counts.jsonl`. This checks each selected seed and task against the Figure 4 accuracy table. No individual predictions are included.
