"""Prespecified paths and constants for the Figure 3 metric-correlation panel."""

from __future__ import annotations

import os
from pathlib import Path


ROOT = Path(os.environ.get("SCALING_LAW_ROOT", "/n/holylabs/rongma_lab/Lab/scaling_law"))
WORK = ROOT / "jingyuan/figure3_final_audit/03_metric_relationship"
REPRESENTATION_RESULTS = (
    ROOT
    / "jingyuan/figure3_final_audit/01_information_scaling/results/01_native_pipeline"
)
T_CELL_RESULTS = WORK / "inputs/preliminary_metrics"
METADATA = (
    ROOT
    / "jingyuan/figure3_final_audit/02_mi_level_task_grid/inputs/03_testing_matrix/03_metadata.csv.gz"
)
OUTPUT = WORK / "results"

SEED = 20260819
GLOBAL_RANK = 8
N_NULL_PERMUTATIONS = 20
N_TOP_NETWORK_EDGES = 10_000


def result_dir(step: str) -> Path:
    return OUTPUT / step
