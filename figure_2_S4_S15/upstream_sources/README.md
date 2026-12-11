# Original upstream source

This tree contains the shared preprocessing and method implementations. Under `jingyuan/dogma_seq/`, `representation_methods/` contains the shared preprocessing and 27 method runners; `pretrained_encoders/` contains the original scGPT, Geneformer and scimilarity adapters. Both are used for DOGMA and COMBAT. `provenance.json` records original source paths and hashes. Folder names describe their current role; the numerical implementations are unchanged. Publication changes replace the lab root with `SCSCALE_PROJECT`, unify legacy checkpoint paths, and retain the saved Figure 2F participant plan. The numbered entry points prepare a separate workspace and set this variable automatically.

Before generating matrices, place the data at these paths relative to `--workspace`:

- `data/COMBAT_CITESeq/COMBAT-CITESeq-DATA.h5ad`: the published COMBAT file used by S1. Its download script remains `figure_S1/01_download.py`.
- `jingyuan/dogma_seq/outputs/log_grid_n500_u25/base/`: the original prepared DOGMA `counts_all_genes_by_cells.mtx.gz`, `features_all_genes.tsv.gz`, `barcodes.tsv.gz`, and `metadata.csv.gz`.
- `jingyuan/dogma_seq/data/processed/GSM5065531_DIG_CTRL_GExp_ATAC_filtered_features.tsv.gz`: the DOGMA feature/Ensembl table.

The DOGMA generator checks the original 21,902 × 36,601 count matrix and its median UMI. It expects the prepared combined input, not a differently filtered GEO matrix. Large data are not included in this code upload.

The COMBAT sample manifest, 60 exact reused cell selections, and fixed-batch participant plan are included. The remaining participant-mixture selections use the original seeds and positive-library rejection rule. Original source repositories, runtime recipes and model checksums are listed in `../01_download_install/upstream/`.

Newly generated representations are not automatically rescored into the frozen step-04 input tables. The validated compact fit/plot reproduction remains available independently of these upstream stages.
