#!/usr/bin/env bash
#SBATCH --job-name=dogma-fm-classic
#SBATCH --partition=gpu_requeue
#SBATCH --gres=gpu:1
# PyTorch in the classic environment supports CUDA architectures through sm_90.
# Exclude the lab's RTX Pro 6000 Blackwell (sm_120) nodes until that environment
# is upgraded; otherwise inference fails with "no kernel image".
#SBATCH --exclude=holygpu7c1710,holygpu7c1713,holygpu7c1716,holygpu7c1728,holygpu7c1731,holygpu7c1734,holygpu7c1910,holygpu7c1913,holygpu7c1916,holygpu7c1928,holygpu7c1931,holygpu7c1934,holygpu7c2110,holygpu7c2113,holygpu7c2116,holygpu7c2128,holygpu7c2131,holygpu7c2134,holygpu7c2310,holygpu7c2313,holygpu7c2316,holygpu7c2328,holygpu7c2331,holygpu7c2334
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00

set -euo pipefail

: "${METHOD:?submit with --export=ALL,METHOD=uce|scfoundation}"
: "${SLURM_ARRAY_TASK_ID:?this script must run as an array}"

PROJECT=/n/holylabs/rongma_lab/Lab/scaling_law
PIPELINE="$PROJECT/jingyuan/dogma_seq/representation_benchmark_v2"
PYTHON="$PROJECT/singlecell_representation_models/environments/foundation-classic-py311/bin/python"

cd "$PROJECT"
"$PYTHON" "$PIPELINE/scripts/06_run_classic_foundation.py" \
  --method "$METHOD" \
  --manifest-index "$SLURM_ARRAY_TASK_ID"
