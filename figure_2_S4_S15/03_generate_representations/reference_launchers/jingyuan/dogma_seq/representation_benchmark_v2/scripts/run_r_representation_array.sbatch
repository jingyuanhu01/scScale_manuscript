#!/usr/bin/env bash
#SBATCH --job-name=dogma-repr-r
#SBATCH --partition=shared
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00

set -euo pipefail
: "${METHOD:?submit with --export=ALL,METHOD=glmpca|zinbwave|scdha}"
: "${SLURM_ARRAY_TASK_ID:?this script must run as an array}"
PROJECT=/n/holylabs/rongma_lab/Lab/scaling_law
PIPELINE="$PROJECT/jingyuan/dogma_seq/representation_benchmark_v2"
PYTHON=/n/home12/jingyuanhu/.conda/envs/scvi-scaling-law/bin/python
cd "$PROJECT"
"$PYTHON" "$PIPELINE/scripts/09_run_r_representation.py" \
  --method "$METHOD" --manifest-index "$SLURM_ARRAY_TASK_ID"
