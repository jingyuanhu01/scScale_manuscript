# 09. scVI companion

`code/01`–`07` retain preparation, training, feature extraction, evaluation, fitting, final plotting and validation. Estimator-contract checks and the trajectory compatibility helper are retained. The full plot source has been restricted to the final companion; diagnostic plots are removed. The fast path uses exported UMAPs, heatmap values, frozen tree vertices/edges, density curves, network edges, and information curves. It never loads a model. Raw training and full scientific validation still require the omitted inputs and per-model outputs.

Run all final figures with `python figure_3_S16_S21/render.py` from the repository root. The original analysis scripts should be used in the layout restored by `prepare_analysis.py`, not directly from these reorganized folders.
