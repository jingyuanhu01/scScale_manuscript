# 02. Scaling law fits

Generate common molecular views with `code/native/01_generate_log_umi_views.py`, generate the task representations in stages 03–05, and fit with `05_fit_representation_information_scaling.R`. The final main-panel pseudotime is the rank-one fit from `08_fit_pseudotime_1d.R`. `code/global_rna/` supplies the main RNA calibration; `code/pathway_calibration/` is the separate full-cohort calibration used for DEG/pathway detection. Only final curve/point/parameter tables are bundled.

Run all final figures with `python figure_3_S16_S21/render.py` from the repository root. The original analysis scripts should be used in the layout restored by `prepare_analysis.py`, not directly from these reorganized folders.
