#!/bin/bash
#SBATCH --job-name=f3-scgpt-frozen
#SBATCH --account=rongma_lab
#SBATCH --partition=gpu_test
#SBATCH --gres=gpu:nvidia_a100_3g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/figure3_scgpt_pretrained/logs/infer-%j.log
set -eo pipefail
source /etc/profile
module load python/3.10.13-fasrc01
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
root=/n/holylabs/rongma_lab/Lab/scaling_law
layer="$root/foundation_panelB_gpu_transfer_bundle/Application/Layer 1A"
exec "$layer/.venv-gpu/bin/python" "$root/jingyuan/figure3_scgpt_pretrained/code/01_infer.py" --shard "${SLURM_ARRAY_TASK_ID}" --shards 2
