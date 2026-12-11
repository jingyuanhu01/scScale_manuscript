# 06. DEG analysis

The limma-voom source and aggregation code use paired-donor pseudobulk counts from stage 07. The detection heatmap source retains its gene ordering and source-table construction. The separate marker snapshot notebook supplies the frozen marker contract used by scVI and the original task metrics. Only the plotted TCM 16h-versus-0h detection values are bundled.

Run all final figures with `python figure_3_S16_S21/render.py` from the repository root. The original analysis scripts should be used in the layout restored by `prepare_analysis.py`, not directly from these reorganized folders.
