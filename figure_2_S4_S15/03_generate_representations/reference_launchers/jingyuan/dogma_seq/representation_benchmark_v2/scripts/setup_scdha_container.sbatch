#!/usr/bin/env bash
#SBATCH --job-name=scdha-container
#SBATCH --partition=shared
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/n/holylabs/rongma_lab/Lab/scaling_law/singlecell_representation_models/download_logs/scdha-container-%j.log
set -euo pipefail
PROJECT=/n/holylabs/rongma_lab/Lab/scaling_law
OUT="$PROJECT/singlecell_representation_models/containers/rocker-r44.sif"
mkdir -p "$(dirname "$OUT")"
if [[ ! -f "$OUT" ]]; then
  singularity pull "$OUT" docker://rocker/r-ver:4.4.1
fi
singularity exec --bind /n,/tmp "$OUT" \
  "$PROJECT/singlecell_representation_models/environments/nonfoundation-r44/bin/Rscript" \
  -e 'library(torch); stopifnot(torch::torch_is_installed()); cat("scDHA container torch OK\n")'
