#!/bin/bash
#SBATCH --job-name=tcell_source
#SBATCH --partition=shared
#SBATCH --time=08:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --output=/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/tcell_information_scaling/logs/tcell_source_%j.out
#SBATCH --error=/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/tcell_information_scaling/logs/tcell_source_%j.err

source /etc/profile
set -euo pipefail

ROOT=/n/holylabs/rongma_lab/Lab/scaling_law
WORK="$ROOT/jingyuan/tcell_information_scaling"
RAW="$WORK/input/raw"
BASE=https://trynkalab.cog.sanger.ac.uk/3obj

mkdir -p "$RAW" "$WORK/logs"
cd "$RAW"

download() {
  local name="$1"
  if [[ -s "$name" ]]; then
    echo "Reusing $name"
  else
    curl --fail --location --retry 5 --retry-delay 10 --continue-at - \
      --output "$name" "$BASE/$name"
  fi
}

download phase2_data_qced_cells_cellCycleScored_cellMetadata.csv.gz
download phase2_data_qced_cells_cellCycleScored_geneMetadata.csv.gz
download phase2_data_qced_cells_cellCycleScored.mtx.gz

sha256sum \
  phase2_data_qced_cells_cellCycleScored_cellMetadata.csv.gz \
  phase2_data_qced_cells_cellCycleScored_geneMetadata.csv.gz \
  phase2_data_qced_cells_cellCycleScored.mtx.gz \
  > 01_source_sha256.txt

curl --silent --show-error --location \
  https://trynkalab.sanger.ac.uk/ \
  --output 01_source_landing_page.html

echo "Source download complete."
