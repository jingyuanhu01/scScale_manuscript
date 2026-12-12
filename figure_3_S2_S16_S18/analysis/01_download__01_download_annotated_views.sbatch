#!/bin/bash
#SBATCH --job-name=tcell_views
#SBATCH --partition=shared
#SBATCH --time=06:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --output=/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/tcell_information_scaling/logs/tcell_views_%j.out
#SBATCH --error=/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/tcell_information_scaling/logs/tcell_views_%j.err

source /etc/profile
set -euo pipefail

ROOT=/n/holylabs/rongma_lab/Lab/scaling_law
WORK="$ROOT/jingyuan/tcell_information_scaling"
RAW="$WORK/input/raw"
BASE=https://trynkalab.cog.sanger.ac.uk

mkdir -p "$RAW" "$WORK/logs"
cd "$RAW"

FILES=(
  restingCells_CD4only_HVGs_processed.h5ad
  stimulatedCells_highlyActiveCD4_16h_HVGs_processed.h5ad
  stimulatedCells_highlyActiveCD4_40h_HVGs_processed.h5ad
  stimulatedCells_highlyActiveCD4_5d_HVGs_processed.h5ad
  stimulatedCells_lowlyActiveCD4_HVGs_processed.h5ad
)

for name in "${FILES[@]}"; do
  if [[ -s "$name" ]]; then
    echo "Reusing $name"
  else
    curl --fail --location --retry 5 --retry-delay 10 --continue-at - \
      --output "$name" "$BASE/$name"
  fi
done

sha256sum "${FILES[@]}" > 01_annotated_views_sha256.txt
echo "Annotated view download complete."
