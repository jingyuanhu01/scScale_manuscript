# 03 — Generate representations

[All 30 methods: source code and parameters](METHODS.md).

The source folders are `representation_methods` (shared preprocessing and 27 runners) and `pretrained_encoders` (scGPT, Geneformer and scimilarity). They form one workflow for both datasets.

The original preprocessing and encoder runners for all 30 manuscript methods are included under [upstream_sources](../upstream_sources/). Run one method/view at a time in the appropriate software environment:

```sh
python figure_2_S4_S15/03_generate_representations/run.py dogma \
  --workspace /path/to/workspace --method pca --index 0
python figure_2_S4_S15/03_generate_representations/run.py combat \
  --workspace /path/to/workspace --method scgpt --index 0 \
  --python /path/to/scgpt-environment/bin/python
```

DOGMA indices are 0–45; COMBAT indices are 0–109. Use `--dry-run` to inspect dispatch without loading a model. Original launcher batch sizes are applied automatically; explicit extra arguments such as `--batch-size` override them. GPU methods need an allocated CUDA GPU; this entry point does not submit jobs or reserve hardware.

Outputs are method-specific `.npz` files containing representations, cell IDs and metadata under the workspace's original experiment directories. Preprocessing and training parameters remain in the original source files. scGPT, Geneformer and scimilarity retain their original implementations; the other methods use the shared 30-method runner/adapters.

Figure 2F uses its archived PCA exporter:

```sh
python figure_2_S4_S15/03_generate_representations/run.py combat-fixed-batch \
  --workspace /path/to/workspace --method pca --index 0
```

Repeat indices 0–499. This exporter writes PCA/ADT binary arrays, dimensions and cell IDs.

[Environment and checkpoint setup](../01_download_install/upstream/README.md). Weights, installed environments and raw matrices are not bundled. Step 04 continues to use the finalized information-score tables; regenerating representations does not automatically replace those tables.
