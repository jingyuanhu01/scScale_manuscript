# 07. Pathway analysis

Pseudobulk preparation, full-reference edgeR/fgsea, nested thinning, and aggregation code are retained. The pooled probability/calibration source supports Figure 3E. The original configs specify the Hallmark gene-set input and full-data target definitions. Only the pooled plotted curves and asymptote parameters are bundled; the six highlighted curves and gray background curves are all used in the final panel.

Run all final figures with `python figure_3_S16_S21/render.py` from the repository root. The original analysis scripts should be used in the layout restored by `prepare_analysis.py`, not directly from these reorganized folders.
