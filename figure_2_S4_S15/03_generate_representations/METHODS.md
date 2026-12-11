# Representation code and parameters

The shared implementations in `upstream_sources` generate the 30 methods for DOGMA and COMBAT. The table links every method to its implementation and metadata saved with the actual plotted representations. Metadata records all views, including their seeds and any recorded runtime/model settings. Parameters not recorded in metadata remain explicit in the linked implementation and pinned upstream software.

| Method | Encoder implementation | DOGMA run metadata | COMBAT run metadata |
|---|---|---|---|
| pca | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) | [parameters](recorded_parameters/dogma_pca.json) | [parameters](recorded_parameters/combat_pca.json) |
| factor_analysis | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) | [parameters](recorded_parameters/dogma_factor_analysis.json) | [parameters](recorded_parameters/combat_factor_analysis.json) |
| ica | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) | [parameters](recorded_parameters/dogma_ica.json) | [parameters](recorded_parameters/combat_ica.json) |
| nmf | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) | [parameters](recorded_parameters/dogma_nmf.json) | [parameters](recorded_parameters/combat_nmf.json) |
| glmpca | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/09_run_r_representation.py) | [parameters](recorded_parameters/dogma_glmpca.json) | [parameters](recorded_parameters/combat_glmpca.json) |
| umap | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) | [parameters](recorded_parameters/dogma_umap.json) | [parameters](recorded_parameters/combat_umap.json) |
| tsne | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) | [parameters](recorded_parameters/dogma_tsne.json) | [parameters](recorded_parameters/combat_tsne.json) |
| phate | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) | [parameters](recorded_parameters/dogma_phate.json) | [parameters](recorded_parameters/combat_phate.json) |
| diffusion_maps | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) | [parameters](recorded_parameters/dogma_diffusion_maps.json) | [parameters](recorded_parameters/combat_diffusion_maps.json) |
| spectral_embedding | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) | [parameters](recorded_parameters/dogma_spectral_embedding.json) | [parameters](recorded_parameters/combat_spectral_embedding.json) |
| autoencoder | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) | [parameters](recorded_parameters/dogma_autoencoder.json) | [parameters](recorded_parameters/combat_autoencoder.json) |
| simclr | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) | [parameters](recorded_parameters/dogma_simclr.json) | [parameters](recorded_parameters/combat_simclr.json) |
| scvi | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) | [parameters](recorded_parameters/dogma_scvi.json) | [parameters](recorded_parameters/combat_scvi.json) |
| ldvae | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/03_run_representation.py) | [parameters](recorded_parameters/dogma_ldvae.json) | [parameters](recorded_parameters/combat_ldvae.json) |
| dca | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/10_run_legacy_representation.py) | [parameters](recorded_parameters/dogma_dca.json) | [parameters](recorded_parameters/combat_dca.json) |
| scdha | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/09_run_r_representation.py) | [parameters](recorded_parameters/dogma_scdha.json) | [parameters](recorded_parameters/combat_scdha.json) |
| scscope | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/10_run_legacy_representation.py) | [parameters](recorded_parameters/dogma_scscope.json) | [parameters](recorded_parameters/combat_scscope.json) |
| saucie | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/10_run_legacy_representation.py) | [parameters](recorded_parameters/dogma_saucie.json) | [parameters](recorded_parameters/combat_saucie.json) |
| graph_sc | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/10_run_legacy_representation.py) | [parameters](recorded_parameters/dogma_graph_sc.json) | [parameters](recorded_parameters/combat_graph_sc.json) |
| concerto | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/10_run_legacy_representation.py) | [parameters](recorded_parameters/dogma_concerto.json) | [parameters](recorded_parameters/combat_concerto.json) |
| scgpt | [source](../upstream_sources/jingyuan/dogma_seq/pca_scaling_pipeline/02c_scgpt.py) | [parameters](recorded_parameters/dogma_scgpt.json) | [parameters](recorded_parameters/combat_scgpt.json) |
| geneformer | [source](../upstream_sources/jingyuan/dogma_seq/pca_scaling_pipeline/02d_geneformer.py) | [parameters](recorded_parameters/dogma_geneformer.json) | [parameters](recorded_parameters/combat_geneformer.json) |
| scimilarity | [source](../upstream_sources/jingyuan/dogma_seq/pca_scaling_pipeline/02e_scimilarity.py) | [parameters](recorded_parameters/dogma_scimilarity.json) | [parameters](recorded_parameters/combat_scimilarity.json) |
| uce | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/06_run_classic_foundation.py) | [parameters](recorded_parameters/dogma_uce.json) | [parameters](recorded_parameters/combat_uce.json) |
| scfoundation | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/06_run_classic_foundation.py) | [parameters](recorded_parameters/dogma_scfoundation.json) | [parameters](recorded_parameters/combat_scfoundation.json) |
| cellplm | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/07_run_python_foundation.py) | [parameters](recorded_parameters/dogma_cellplm.json) | [parameters](recorded_parameters/combat_cellplm.json) |
| nicheformer | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/07_run_python_foundation.py) | [parameters](recorded_parameters/dogma_nicheformer.json) | [parameters](recorded_parameters/combat_nicheformer.json) |
| state | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/08_run_cli_foundation.py) | [parameters](recorded_parameters/dogma_state.json) | [parameters](recorded_parameters/combat_state.json) |
| scprint2 | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/08_run_cli_foundation.py) | [parameters](recorded_parameters/dogma_scprint2.json) | [parameters](recorded_parameters/combat_scprint2.json) |
| transcriptformer | [source](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/08_run_cli_foundation.py) | [parameters](recorded_parameters/dogma_transcriptformer.json) | [parameters](recorded_parameters/combat_transcriptformer.json) |

## Shared preprocessing and software

- [Preprocessing adapters](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/src/dogma_repr/adapters.py) and [transformations](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/src/dogma_repr/preprocessing.py).
- [Method preprocessing configuration](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/configs/method_preprocessing.tsv).
- [COMBAT dataset adapter](../upstream_sources/jingyuan/combat_batch_scaling/representation_pipeline/10_run_expanded_representation.py).
- [Legacy neural-network implementations](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/legacy_representation_worker.py) and [R implementations](../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/scripts/run_r_representation.R).
- [Environment recipes, pinned external sources and checkpoint inventory](../01_download_install/upstream/README.md).

## Launch-time overrides

The portable `run.py` now preserves the original launcher batch sizes: CellPLM 32, Nicheformer 32, STATE 64, scPRINT-2 16 and TranscriptFormer 32. An explicit `--batch-size` overrides these values. Other model parameters come from the linked original runners.

[Original launch scripts](reference_launchers/) are preserved for inspection, including environment variables, container invocation and hardware/thread settings. They retain Harvard paths and historical scheduler settings; they are reference files, not portable submission commands. Some original combined launchers continue into downstream scoring, which is outside this representation-only update. Use `run.py` to generate representations.

scGPT, Geneformer and scimilarity outputs were originally reused from the earlier frozen-model runs. Their original implementations and the migration script are included, and the saved metadata preserve that provenance.

Reproduction requires the prepared input matrices and pretrained weights listed in the setup documentation. Numerical identity across different hardware/library builds is not guaranteed; this publication audits code and saved metadata without rerunning the encoders.
