#!/usr/bin/env bash
#SBATCH --job-name=dogma02_gpu
#SBATCH --account=rongma_lab
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --array=0-4
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/dogma_seq/pca_scaling_pipeline/outputs/02_logs/gpu_%A_%a.out
#SBATCH --error=/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/dogma_seq/pca_scaling_pipeline/outputs/02_logs/gpu_%A_%a.err
set -euo pipefail

root=/n/holylabs/rongma_lab/Lab/scaling_law
pipeline=${root}/jingyuan/dogma_seq/pca_scaling_pipeline
layer="${root}/foundation_panelB_gpu_transfer_bundle/Application/Layer 1A"
scvi_python=/n/home12/jingyuanhu/.conda/envs/scvi-scaling-law/bin/python
scgpt_python="${layer}/.venv-gpu/bin/python"
geneformer_python=/n/home12/jingyuanhu/.venvs/geneformer-v2/bin/python
geneformer_repo=${root}/singlecell_foundation_models/models/geneformer/Geneformer

module load python/3.10.13-fasrc01
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

for ((manifest_index=SLURM_ARRAY_TASK_ID; manifest_index<46; manifest_index+=5)); do
  PYTHONPATH="${layer}/models/scimilarity_repo/src:${PYTHONPATH:-}" \
    "${scvi_python}" "${pipeline}/02e_scimilarity.py" \
    --manifest-index "${manifest_index}"

  PYTHONPATH="${layer}/models/scGPT_repo:${PYTHONPATH:-}" \
    "${scgpt_python}" "${pipeline}/02c_scgpt.py" \
    --manifest-index "${manifest_index}"

  "${scvi_python}" "${pipeline}/02a_scvi.py" \
    --manifest-index "${manifest_index}"

  PYTHONPATH="${geneformer_repo}:${PYTHONPATH:-}" \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "${geneformer_python}" "${pipeline}/02d_geneformer.py" \
    --manifest-index "${manifest_index}"
done
