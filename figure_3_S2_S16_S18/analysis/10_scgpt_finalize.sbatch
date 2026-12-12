#!/bin/bash
#SBATCH --job-name=f3g-evaluate
#SBATCH --account=rongma_lab
#SBATCH --partition=hsph,sapphire,serial_requeue
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/figure3_scgpt_pretrained/logs/evaluate-%j.log
set -eo pipefail
source /etc/profile
module load R/4.4.3-fasrc01
root=/n/holylabs/rongma_lab/Lab/scaling_law
work=$root/jingyuan/figure3_scgpt_pretrained
py=/n/home12/jingyuanhu/.conda/envs/scvi-scaling-law/bin/python
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1
export SCSCALE_R_LIB=/tmp/f3g_rlib_$SLURM_JOB_ID
mkdir -p "$SCSCALE_R_LIB"
# Pin the legacy API used by the original scVI comparison.
legacy_revision=bde8995fa3e4c7435eeb0fc828fdd0af275dd638
legacy_source=/tmp/f3g_scscale_$SLURM_JOB_ID
mkdir -p "$legacy_source"
git -C "$root/packages/scScale" archive "$legacy_revision" | tar -x -C "$legacy_source"
R CMD INSTALL -l "$SCSCALE_R_LIB" "$legacy_source"
Rscript "$work/code/09_contract.R"
if [ ! -s "$work/recovery.csv" ]; then "$py" "$work/code/03_evaluate.py"; fi
Rscript "$work/code/04_information.R"
"$py" "$work/code/05_export.py"
