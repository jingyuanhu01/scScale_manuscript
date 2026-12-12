#!/bin/bash
#SBATCH --job-name=f3g-validate-plot
#SBATCH --account=rongma_lab
#SBATCH --partition=hsph,sapphire,serial_requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/figure3_scgpt_pretrained/logs/plot-%j.log
set -eo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
w=/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/figure3_scgpt_pretrained
py=/n/home12/jingyuanhu/.conda/envs/scvi-scaling-law/bin/python
"$py" "$w/code/06_validate.py"
"$py" "$w/code/07_plot.py"
