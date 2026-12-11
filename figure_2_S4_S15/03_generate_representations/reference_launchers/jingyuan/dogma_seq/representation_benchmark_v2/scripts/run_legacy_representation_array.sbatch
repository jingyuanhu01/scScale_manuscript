#!/usr/bin/env bash
#SBATCH --job-name=dogma-repr-legacy
#SBATCH --partition=shared
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=48:00:00
set -euo pipefail
: "${METHOD:?submit with --export=ALL,METHOD=dca|scscope|saucie|graph_sc|concerto}"
: "${SLURM_ARRAY_TASK_ID:?this script must run as an array}"
export CUDA_VISIBLE_DEVICES=""
export TF_CPP_MIN_LOG_LEVEL=2
PROJECT=/n/holylabs/rongma_lab/Lab/scaling_law
PIPELINE="$PROJECT/jingyuan/dogma_seq/representation_benchmark_v2"
PYTHON=/n/home12/jingyuanhu/.conda/envs/scvi-scaling-law/bin/python
cd "$PROJECT"
"$PYTHON" "$PIPELINE/scripts/10_run_legacy_representation.py" --method "$METHOD" --manifest-index "$SLURM_ARRAY_TASK_ID"
