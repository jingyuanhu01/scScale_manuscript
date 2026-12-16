#!/usr/bin/env bash
set -euo pipefail

LAB_ROOT="@ROOT@"
ROOT="$LAB_ROOT/work/pretraining_cell_scaling"
INPUT_ROOT="$ROOT/data/pretraining_umi_scaling"
CHECKPOINT_ROOT="$ROOT/outputs/pretraining_umi_scaling/scgpt_checkpoints"
REP_ROOT="$ROOT/outputs/pretraining_umi_scaling/dogma_scgpt_representations"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

for seed in 0 1 2; do
  test -f "$INPUT_ROOT/seed_${seed}/_SUCCESS"
  model_index=$((seed * 8 + 7))
  for label in rho0250 rho0500 rho1000 rho2000 rho4000 rho7000; do
    export PRETRAINING_UMI_INPUT="$INPUT_ROOT/seed_${seed}/sctab_seed${seed}_n222000_${label}_panel2000.h5ad"
    export PRETRAINING_UMI_MODEL_ID="sctab_seed${seed}_n222000_${label}_scgpt"
    export PRETRAINING_UMI_OUTPUT_ROOT="$CHECKPOINT_ROOT"
    python "$ROOT/scripts/08_train_scgpt.py" --model-index "$model_index" --num-workers 4
    export PRETRAINING_UMI_CHECKPOINT_ROOT="$CHECKPOINT_ROOT"
    export PRETRAINING_UMI_OUTPUT_ROOT="$REP_ROOT"
    python "$ROOT/scripts/09_embed_dogma_scgpt.py" --model-index "$model_index" --num-workers 4
  done
done
