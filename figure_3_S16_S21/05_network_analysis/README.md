# 05. Network analysis

The native representation generator, count-selection helper, snapshot analysis and Jaccard source are retained. The snapshot threshold is pinned to 0.20, matching the saved main-figure edge table and configuration; the server source had drifted to 0.25. S21 explicitly overrides this setting to its own 0.25 threshold. The fast path reads only frozen nodes, edges and the Jaccard summary.

Run all final figures with `python figure_3_S16_S21/render.py` from the repository root. The original analysis scripts should be used in the layout restored by `prepare_analysis.py`, not directly from these reorganized folders.
