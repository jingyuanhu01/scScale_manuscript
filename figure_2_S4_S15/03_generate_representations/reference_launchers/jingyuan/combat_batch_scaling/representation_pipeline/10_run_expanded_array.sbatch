#!/usr/bin/env bash
#SBATCH --account=rongma_lab
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
set -euo pipefail
: "${METHOD:?METHOD must be set}"
: "${SLURM_ARRAY_TASK_ID:?Must run as an array}"
root=/n/holylabs/rongma_lab/Lab/scaling_law
work=${root}/jingyuan/combat_batch_scaling
pipeline=${work}/representation_pipeline
envs=${root}/singlecell_representation_models/environments
modern=/n/home12/jingyuanhu/.conda/envs/scvi-scaling-law/bin/python
python=${modern}
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
extra=()
case "$METHOD" in
  uce|scfoundation) python=${envs}/foundation-classic-py311/bin/python ;;
  cellplm|nicheformer) python=${envs}/foundation-${METHOD}-py311/bin/python; extra=(--batch-size 32) ;;
  state|scprint2|transcriptformer)
    python=${envs}/foundation-${METHOD}-py311/bin/python
    export LD_LIBRARY_PATH="/n/home12/jingyuanhu/.conda/envs/scvi-scaling-law/lib:${LD_LIBRARY_PATH:-}"
    case "$METHOD" in state) extra=(--batch-size 64);; scprint2) extra=(--batch-size 16);; transcriptformer) extra=(--batch-size 32);; esac
    if [[ "$METHOD" == transcriptformer ]]; then
      # This system-site-packages venv inherits NVIDIA wheels from the base
      # conda environment, outside its own torch-relative library search path.
      for libdir in /n/home12/jingyuanhu/.conda/envs/scvi-scaling-law/lib/python3.11/site-packages/nvidia/*/lib; do
        [[ -d "$libdir" ]] || continue
        export LD_LIBRARY_PATH="${libdir}:${LD_LIBRARY_PATH}"
      done
    fi
    ;;
  scdha)
    image=${root}/singlecell_representation_models/containers/rocker-r44.sif
    export DOGMA_R_COMMAND="singularity exec --bind /n,/tmp $image ${envs}/nonfoundation-r44/bin/Rscript"
    ;;
  dca|scscope|saucie|graph_sc|concerto) export CUDA_VISIBLE_DEVICES="" TF_CPP_MIN_LOG_LEVEL=2 ;;
esac
cd "$root"
case "$METHOD" in
  scgpt|geneformer|scimilarity) ;; # Validated matching frozen-model outputs are reused.
  *) "$python" "$pipeline/10_run_expanded_representation.py" --method "$METHOD" --manifest-index "$SLURM_ARRAY_TASK_ID" "${extra[@]}" ;;
esac
module load R/4.4.3-fasrc01
export R_LIBS_USER="${root}/.rlib:${root}/r_libs/seurat:${R_LIBS_USER:-}"
Rscript "$pipeline/11_compute_expanded_mi.R" \
  --root "$root" --run-dir "$work/outputs/02_fixed10k_representation_bank" \
  --manifest-index "$SLURM_ARRAY_TASK_ID" --method "$METHOD" --python "$modern"
