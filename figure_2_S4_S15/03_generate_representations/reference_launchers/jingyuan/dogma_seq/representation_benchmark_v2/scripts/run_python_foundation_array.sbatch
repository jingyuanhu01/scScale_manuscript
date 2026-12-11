#!/usr/bin/env bash
#SBATCH --job-name=dogma-fm-python
#SBATCH --partition=gpu_requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --exclude=holygpu7c1710
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00

set -euo pipefail
: "${METHOD:?submit with --export=ALL,METHOD=cellplm|nicheformer|tahoe_x1}"
: "${SLURM_ARRAY_TASK_ID:?this script must run as an array}"

PROJECT=/n/holylabs/rongma_lab/Lab/scaling_law
PIPELINE="$PROJECT/jingyuan/dogma_seq/representation_benchmark_v2"
ENV_ROOT="$PROJECT/singlecell_representation_models/environments"

case "$METHOD" in
  cellplm) PYTHON="$ENV_ROOT/foundation-cellplm-py311/bin/python"; BATCH_SIZE=32 ;;
  nicheformer) PYTHON="$ENV_ROOT/foundation-nicheformer-py311/bin/python"; BATCH_SIZE=32 ;;
  tahoe_x1) PYTHON="$ENV_ROOT/foundation-tahoe-x1-py311/bin/python"; BATCH_SIZE=32 ;;
  *) echo "unsupported method: $METHOD" >&2; exit 2 ;;
esac

cd "$PROJECT"
"$PYTHON" "$PIPELINE/scripts/07_run_python_foundation.py" \
  --method "$METHOD" \
  --manifest-index "$SLURM_ARRAY_TASK_ID" \
  --batch-size "$BATCH_SIZE"
