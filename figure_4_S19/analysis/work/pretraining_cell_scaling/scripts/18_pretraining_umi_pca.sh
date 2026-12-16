#!/usr/bin/env bash
set -euo pipefail

ROOT=@ROOT@/work/pretraining_cell_scaling
INPUT_ROOT="$ROOT/data/pretraining_umi_scaling"
BASIS_ROOT="$ROOT/outputs/pretraining_umi_scaling/pca_bases"
REP_ROOT="$ROOT/outputs/pretraining_umi_scaling/dogma_pca_projections"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1

for seed in 0 1 2; do
  test -f "$INPUT_ROOT/seed_${seed}/_SUCCESS"
  model_index=$((seed * 8 + 7))
  for label in rho0250 rho0500 rho1000 rho2000 rho4000 rho7000; do
    export PRETRAINING_UMI_INPUT="$INPUT_ROOT/seed_${seed}/sctab_seed${seed}_n222000_${label}_panel2000.h5ad"
    export PRETRAINING_UMI_MODEL_ID="sctab_seed${seed}_n222000_${label}_pca10"
    export PRETRAINING_UMI_OUTPUT_ROOT="$BASIS_ROOT"
    python "$ROOT/scripts/05_fit_pca_bases.py" --basis-index "$model_index"
  done
done

export PRETRAINING_UMI_BASIS_ROOT="$BASIS_ROOT"
export PRETRAINING_UMI_OUTPUT_ROOT="$REP_ROOT"
export PRETRAINING_UMI_EXPECTED_COUNT=18
python "$ROOT/scripts/06_project_dogma_pca.py"
