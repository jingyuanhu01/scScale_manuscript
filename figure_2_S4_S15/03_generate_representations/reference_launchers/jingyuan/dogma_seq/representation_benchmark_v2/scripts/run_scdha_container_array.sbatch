#!/usr/bin/env bash
#SBATCH --job-name=dogma-scdha
#SBATCH --partition=shared
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
set -euo pipefail
: "${SLURM_ARRAY_TASK_ID:?this script must run as an array}"
PROJECT=/n/holylabs/rongma_lab/Lab/scaling_law
PIPELINE="$PROJECT/jingyuan/dogma_seq/representation_benchmark_v2"
IMAGE="$PROJECT/singlecell_representation_models/containers/rocker-r44.sif"
PYTHON=/n/home12/jingyuanhu/.conda/envs/scvi-scaling-law/bin/python
export DOGMA_R_COMMAND="singularity exec --bind /n,/tmp $IMAGE $PROJECT/singlecell_representation_models/environments/nonfoundation-r44/bin/Rscript"
cd "$PROJECT"
"$PYTHON" "$PIPELINE/scripts/09_run_r_representation.py" \
  --method scdha --manifest-index "$SLURM_ARRAY_TASK_ID"
