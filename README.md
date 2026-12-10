# scScale manuscript

Reproduction code for Figure S1 and Figure 2 using [scScale](https://github.com/ChesleaZ/scScale). Figure S1 is available below; Figure 2 is next. Other figures retain their original pipelines.

## Install

Python 3.11 and R 4.4 were used.

```sh
pip install -r requirements.txt
Rscript -e 'install.packages("remotes"); remotes::install_github("ChesleaZ/scScale@426704f446f7b6e6306919a1f3edd8dbd79defcd")'
```

## Figure S1

Run from the repository root:

```sh
python figure_S1/01_download.py
python figure_S1/02_subsample.py
python figure_S1/03_plot.py
```

The compact intermediate data are included: **run step 03 alone** to refit and plot all four panels. Outputs are `figure_S1/output/figure_S1.pdf` and `.png`, with fitted parameters and R session information alongside them.

Step 01 downloads the published [COMBAT dataset](https://zenodo.org/records/5139561) (6.4 GB) and checks its MD5. Step 02 uses 4,000 cells from sample H00067-Ha001E-PBGa, a fixed 2,000-gene list, and seeded UMI thinning. It requires approximately 12 GB RAM. Step 03 calls scScale for the MP/BBP fits and affine spike calibration; Python draws the panels.

[Sampling and normalization settings](figure_S1/intermediate/methods.json) · [Intermediate checksums](figure_S1/intermediate/SHA256SUMS)

[Validation](figure_S1/validation.json): rebuilding from raw counts reproduced the bundled numeric data exactly; scScale fits matched the original S1 results within floating-point precision.
