#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 METHOD [full-depth|all|retry-missing]" >&2
  exit 2
fi

METHOD=$1
SCOPE=${2:-full-depth}
PROJECT=/n/holylabs/rongma_lab/Lab/scaling_law
PIPELINE="$PROJECT/jingyuan/dogma_seq/representation_benchmark_v2"
LOG_DIR="$PIPELINE/outputs/logs/representations"
LEDGER="$PIPELINE/progress/submitted_jobs.tsv"
PYTHON=/n/home12/jingyuanhu/.conda/envs/scvi-scaling-law/bin/python
mkdir -p "$LOG_DIR" "$(dirname "$LEDGER")"

case "$SCOPE" in
  full-depth) ARRAY=45 ;;
  all) ARRAY=0-45%12 ;;
  retry-missing)
    ARRAY=$("$PYTHON" "$PIPELINE/scripts/missing_representation_indices.py" --method "$METHOD" --pipeline "$PIPELINE")
    if [[ -z "$ARRAY" ]]; then
      echo "no missing outputs for $METHOD"
      exit 0
    fi
    ;;
  *) echo "scope must be full-depth, all, or retry-missing" >&2; exit 2 ;;
esac

case "$METHOD" in
  pca|nmf) MEM=32G; TIME=04:00:00 ;;
  umap|tsne|phate|diffusion_maps|spectral_embedding) MEM=48G; TIME=12:00:00 ;;
  factor_analysis|ica) MEM=64G; TIME=24:00:00 ;;
  scvi|ldvae|autoencoder|simclr)
    MEM=64G
    TIME=24:00:00
    ARRAY=${ARRAY/0-45%12/0-45%4}
    if [[ "$SCOPE" == retry-missing ]]; then ARRAY="${ARRAY}%4"; fi
    ;;
  *) echo "method runner is not ready: $METHOD" >&2; exit 2 ;;
esac

SBATCH_EXTRA=()
if [[ "$METHOD" == scvi || "$METHOD" == ldvae || "$METHOD" == autoencoder || "$METHOD" == simclr ]]; then
  # holygpu7c1710 consistently raises CUDA "no kernel image" errors with
  # this pinned PyTorch environment; every other tested GPU node succeeds.
  SBATCH_EXTRA=(--partition=gpu_requeue --gres=gpu:1 --exclude=holygpu7c1710)
fi

JOB_ID=$(sbatch --parsable \
  "${SBATCH_EXTRA[@]}" \
  --job-name="repr-$METHOD" \
  --array="$ARRAY" \
  --mem="$MEM" \
  --time="$TIME" \
  --output="$LOG_DIR/${METHOD}-%A_%a.log" \
  --export="ALL,METHOD=$METHOD" \
  "$PIPELINE/scripts/run_representation_array.sbatch")

if [[ ! -f "$LEDGER" ]]; then
  printf 'method\tjob_id\tscope\tsubmitted_at\n' > "$LEDGER"
fi
LEDGER_SCOPE=$SCOPE
if [[ "$SCOPE" == retry-missing ]]; then
  LEDGER_SCOPE="retry-missing_exclude-holygpu7c1710"
fi
printf '%s\t%s\t%s\t%s\n' "$METHOD" "$JOB_ID" "$LEDGER_SCOPE" "$(date -u +%FT%TZ)" >> "$LEDGER"
echo "$JOB_ID"
