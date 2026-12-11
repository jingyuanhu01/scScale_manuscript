#!/usr/bin/env bash
#SBATCH --job-name=scprint2-db
#SBATCH --partition=shared
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/n/holylabs/rongma_lab/Lab/scaling_law/singlecell_representation_models/download_logs/scprint2-lamindb-%j.log
set -euo pipefail
PROJECT=/n/holylabs/rongma_lab/Lab/scaling_law
ENV="$PROJECT/singlecell_representation_models/environments/foundation-scprint2-py311"
STORAGE="$PROJECT/singlecell_representation_models/lamindb/scprint2"
# The venv inherits compiled pandas/numpy from the canonical conda runtime.
export LD_LIBRARY_PATH="/n/home12/jingyuanhu/.conda/envs/scvi-scaling-law/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "$STORAGE"
"$ENV/bin/python" - <<PY
import lamindb as ln
try:
    ln.connect("anonymous/dogma-scprint2")
except Exception:
    ln.setup.init(storage="$STORAGE", name="dogma-scprint2", modules="bionty")
from scdataloader.utils import populate_my_ontology, _adding_scbasecamp_genes
populate_my_ontology(
    organisms=["NCBITaxon:9606"],
    genes_from=["NCBITaxon:9606"],
    sex=["PATO:0000384", "PATO:0000383"],
    celltypes=None, ethnicities=None, assays=None, tissues=None,
    diseases=None, dev_stages=None,
)
_adding_scbasecamp_genes()
print("scPRINT-2 LaminDB setup complete")
PY
