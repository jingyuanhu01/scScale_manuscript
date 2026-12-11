# Representation software and weights

The 30 methods use separate runtimes; they cannot all share one Python environment. The original environment YAMLs are bundled under `../../upstream_sources/jingyuan/dogma_seq/representation_benchmark_v2/envs/`; `modern-versions.txt` records the base runtime. `source_revisions.tsv` pins external source repositories; `checkpoint_inventory.tsv` under the bundled model manifests records weight hashes.

```sh
python figure_2_S4_S15/01_download_install/upstream/fetch_sources.py \
  --workspace /path/to/workspace
```

Prepare the workspace with a step-02/03 `--dry-run` first. Set `SCSCALE_PROJECT` to it, `SCSCALE_MODERN_ENV` to the base Python environment, and `MAMBA_EXE` to micromamba. The original setup recipes can then be run with Bash (no Slurm submission):

```sh
SETUP_TASK=0 bash figure_2_S4_S15/01_download_install/upstream/install_nonfoundation_environments.sh
```

Non-foundation tasks: 0 modern Python, 1 R methods, 2 Concerto/DCA, 3 scScope/SAUCIE, 4 GraphSC. Foundation tasks: 0 UCE/scFoundation, 1 STATE, 2 scPRINT-2, 3 TranscriptFormer, 5 CellPLM, 6 Nicheformer. scGPT, Geneformer and scimilarity use their own upstream environments; select their Python with `--python`.

Put pretrained artifacts under `singlecell_representation_models/checkpoints/` in the workspace, matching the inventory paths and hashes. The included download recipe covers STATE, scPRINT-2, TranscriptFormer, CellPLM and Nicheformer. The five legacy checkpoint bundles must be obtained separately from their upstream projects or restored from the original archive. Source checkout uses `GIT_LFS_SKIP_SMUDGE=1`; it does not download model weights. Observe the upstream licenses/access requirements.

This update publishes code and recorded dependency recipes. It does not reinstall the environments, download checkpoints, or rerun any encoders.

For scPRINT-2, run `setup_scprint2_lamindb.sh` once after installing its environment. For scDHA on a host requiring the original container, run `setup_scdha_container.sh`, then set:

```sh
export DOGMA_R_COMMAND="singularity exec --bind $SCSCALE_PROJECT,/tmp $SCSCALE_PROJECT/singlecell_representation_models/containers/rocker-r44.sif $SCSCALE_PROJECT/singlecell_representation_models/environments/nonfoundation-r44/bin/Rscript"
```

The original COMBAT and frozen-model launches used eight BLAS/OpenMP threads. Set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, and `NUMEXPR_NUM_THREADS` to `8` when reproducing that runtime. For CLI foundation environments that inherit compiled libraries, include `$SCSCALE_MODERN_ENV/lib` in `LD_LIBRARY_PATH`; TranscriptFormer may also need its inherited `site-packages/nvidia/*/lib` directories.
