# 08. Additional task-specific metrics

`code/current/01`–`05` compute and combine the five task families. `code/preliminary/` retains the underlying older metric generators, including classification, DEG, published-pseudotime and WGCNA metrics. The fast path needs only 56 metric cards and their depth series, and writes S16–S20. No review-only correlation grids are produced.

Run all final figures with `python figure_3_S16_S21/render.py` from the repository root. The original analysis scripts should be used in the layout restored by `prepare_analysis.py`, not directly from these reorganized folders.
