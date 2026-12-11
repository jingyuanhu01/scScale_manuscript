# 01 — Install

From the repository root:

```sh
pip install -r requirements.txt
Rscript figure_2_S4_S15/01_download_install/install.R
```

The installer pins scScale to the commit in `../scscale-version.txt`. It also installs ggplot2 if needed. The fixed fit/plot pipeline uses bundled intermediate scores, so it does not download raw data or install the 30 representation packages.

For S1 raw-data reproduction, the existing `figure_S1/01_download.py` and `figure_S1/02_subsample.py` remain available. S1's `03_plot.py` can run directly from the included intermediates.

To regenerate upstream representations, use the separate [software setup recipes](upstream/README.md).
