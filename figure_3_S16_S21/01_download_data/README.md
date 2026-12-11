# 01. Download data

Download scripts retain the eight exact Trynka lab source URLs and filenames. The preparation scripts audit the annotated data, select the three-donor cohort, and prepare the separate full-cohort matrix. Download scripts contain original Slurm settings; adapt them to your system. Nothing is downloaded by `render.py`.

Run all final figures with `python figure_3_S16_S21/render.py` from the repository root. The original analysis scripts should be used in the layout restored by `prepare_analysis.py`, not directly from these reorganized folders.
