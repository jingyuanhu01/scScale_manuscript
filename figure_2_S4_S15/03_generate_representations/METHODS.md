# Representation methods

All 30 methods use the implementations below for DOGMA and COMBAT. Model settings and seeds are explicit in these sources; shared preprocessing is linked below.

| Method | Implementation |
|---|---|
| pca | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) |
| factor_analysis | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) |
| ica | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) |
| nmf | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) |
| glmpca | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/09_run_r_representation.py) |
| umap | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) |
| tsne | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) |
| phate | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) |
| diffusion_maps | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) |
| spectral_embedding | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) |
| autoencoder | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) |
| simclr | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) |
| scvi | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) |
| ldvae | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) |
| dca | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/10_run_legacy_representation.py) |
| scdha | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/09_run_r_representation.py) |
| scscope | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/10_run_legacy_representation.py) |
| saucie | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/10_run_legacy_representation.py) |
| graph_sc | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/10_run_legacy_representation.py) |
| concerto | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/10_run_legacy_representation.py) |
| scgpt | [source](../upstream_sources/jingyuan/dogma_seq/pca_scaling_pipeline/02c_scgpt.py) |
| geneformer | [source](../upstream_sources/jingyuan/dogma_seq/pca_scaling_pipeline/02d_geneformer.py) |
| scimilarity | [source](../upstream_sources/jingyuan/dogma_seq/pca_scaling_pipeline/02e_scimilarity.py) |
| uce | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/06_run_classic_foundation.py) |
| scfoundation | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/06_run_classic_foundation.py) |
| cellplm | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/07_run_python_foundation.py) |
| nicheformer | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/07_run_python_foundation.py) |
| state | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/08_run_cli_foundation.py) |
| scprint2 | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/08_run_cli_foundation.py) |
| transcriptformer | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/08_run_cli_foundation.py) |

## Shared preprocessing and software

- [Preprocessing adapters](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/src/dogma_repr/adapters.py) and [transformations](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/src/dogma_repr/preprocessing.py).
- [Method preprocessing configuration](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/configs/method_preprocessing.tsv).
- [COMBAT dataset adapter](../upstream_sources/jingyuan/combat_batch_scaling/representation_pipeline/10_run_expanded_representation.py).
- [Legacy neural-network implementations](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/legacy_representation_worker.py) and [R implementations](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/run_r_representation.R).
- [Environment recipes, pinned external sources and checkpoint inventory](../01_download_install/upstream/README.md).

Launcher batch sizes are set in `run.py`: CellPLM/Nicheformer/TranscriptFormer 32, STATE 64, scPRINT-2 16. An explicit `--batch-size` overrides these. The shared seed is 20260820; the three original frozen-model runners retain their dataset-specific seed rules.

scGPT, Geneformer and scimilarity use their original frozen-model implementations through the dataset I/O adapter. No migration or scheduler scripts are needed.
