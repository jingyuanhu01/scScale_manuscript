"""Shared source and sampling constants for the numbered testing pipeline."""

from __future__ import annotations

import os
from pathlib import Path


ROOT = Path(os.environ.get(
    "SCALING_LAW_ROOT", "/n/holylabs/rongma_lab/Lab/scaling_law"
))
WORK = ROOT / "jingyuan/figure3_tcell_mi_validation"
SOURCE = ROOT / "jingyuan/tcell_information_scaling/input/raw"
OUTPUTS = WORK / "outputs"

VIEWS = (
    "restingCells_CD4only_HVGs_processed.h5ad",
    "stimulatedCells_lowlyActiveCD4_HVGs_processed.h5ad",
    "stimulatedCells_highlyActiveCD4_16h_HVGs_processed.h5ad",
    "stimulatedCells_highlyActiveCD4_40h_HVGs_processed.h5ad",
    "stimulatedCells_highlyActiveCD4_5d_HVGs_processed.h5ad",
)

CONDITIONS = (
    ("resting_0h", "0h", "Resting"),
    ("low_16h", "16h", "Lowly active"),
    ("high_16h", "16h", "Highly active"),
    ("low_40h", "40h", "Lowly active"),
    ("high_40h", "40h", "Highly active"),
    ("high_5d", "5d", "Highly active"),
)

CELL_TYPES = ("CD4_Naive", "CD4_Memory")
N_DONORS = 3
SELECTION_SEED = 20260819

RAW_COUNTS = SOURCE / "phase2_data_qced_cells_cellCycleScored.mtx.gz"
RAW_CELLS = SOURCE / "phase2_data_qced_cells_cellCycleScored_cellMetadata.csv.gz"
RAW_GENES = SOURCE / "phase2_data_qced_cells_cellCycleScored_geneMetadata.csv.gz"


def condition_lookup() -> dict[tuple[str, str], str]:
    return {(time_point, activation): name for name, time_point, activation in CONDITIONS}


def strata() -> list[tuple[str, str]]:
    return [(condition[0], cell_type) for condition in CONDITIONS for cell_type in CELL_TYPES]
