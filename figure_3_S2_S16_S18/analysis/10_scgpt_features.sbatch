#!/bin/bash
#SBATCH --job-name=f3g-features
#SBATCH --account=rongma_lab
#SBATCH --partition=serial_requeue
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-42%8
#SBATCH --output=/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/figure3_scgpt_pretrained/logs/features-%A_%a.log
set -eo pipefail
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1
export NUMBA_CACHE_DIR=/tmp/f3g_numba_$SLURM_JOB_ID MPLCONFIGDIR=/tmp/f3g_mpl_$SLURM_JOB_ID
exec /n/home12/jingyuanhu/.conda/envs/scvi-scaling-law/bin/python /n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/figure3_scgpt_pretrained/code/02_features.py
