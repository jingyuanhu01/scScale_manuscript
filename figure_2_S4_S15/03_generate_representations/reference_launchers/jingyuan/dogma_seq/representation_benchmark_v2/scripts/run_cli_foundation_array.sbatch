#!/usr/bin/env bash
#SBATCH --job-name=dogma-fm-cli
#SBATCH --partition=gpu_requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --exclude=holygpu7c1710
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00

set -euo pipefail
: "${METHOD:?submit with --export=ALL,METHOD=state|scprint2|transcriptformer}"
: "${SLURM_ARRAY_TASK_ID:?this script must run as an array}"

PROJECT=/n/holylabs/rongma_lab/Lab/scaling_law
PIPELINE="$PROJECT/jingyuan/dogma_seq/representation_benchmark_v2"
ENV_ROOT="$PROJECT/singlecell_representation_models/environments"
# These venvs inherit compiled packages from the canonical conda runtime; make
# its matching C++ runtime visible rather than falling back to the older OS lib.
export LD_LIBRARY_PATH="/n/home12/jingyuanhu/.conda/envs/scvi-scaling-law/lib:${LD_LIBRARY_PATH:-}"
case "$METHOD" in
  state) PYTHON="$ENV_ROOT/foundation-state-py311/bin/python"; BATCH_SIZE=64 ;;
  scprint2) PYTHON="$ENV_ROOT/foundation-scprint2-py311/bin/python"; BATCH_SIZE=16 ;;
  transcriptformer) PYTHON="$ENV_ROOT/foundation-transcriptformer-py311/bin/python"; BATCH_SIZE=32 ;;
  *) echo "unsupported method: $METHOD" >&2; exit 2 ;;
esac
cd "$PROJECT"
"$PYTHON" "$PIPELINE/scripts/08_run_cli_foundation.py" \
  --method "$METHOD" --manifest-index "$SLURM_ARRAY_TASK_ID" \
  --batch-size "$BATCH_SIZE"
