#!/usr/bin/env bash
set -euo pipefail
PROJECT="${SCSCALE_PROJECT:?Set SCSCALE_PROJECT}"
OUT="$PROJECT/singlecell_representation_models/containers/rocker-r44.sif"
mkdir -p "$(dirname "$OUT")"
if [[ ! -f "$OUT" ]]; then
  singularity pull "$OUT" docker://rocker/r-ver:4.4.1
fi
singularity exec --bind "$PROJECT",/tmp "$OUT" \
  "$PROJECT/singlecell_representation_models/environments/nonfoundation-r44/bin/Rscript" \
  -e 'library(torch); stopifnot(torch::torch_is_installed()); cat("scDHA container torch OK\n")'
