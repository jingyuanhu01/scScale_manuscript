"""Prespecified configuration for Figure 3 representation-information scaling."""

from __future__ import annotations

import os
from pathlib import Path


ROOT = Path(os.environ.get(
    "SCALING_LAW_ROOT", "/n/holylabs/rongma_lab/Lab/scaling_law"
))
WORK = ROOT / "jingyuan/figure3_final_audit/01_information_scaling"
INPUT = WORK / "inputs/05_scscale_hvg_matrix"
METADATA = WORK / "inputs/metadata/03_metadata.csv.gz"
PUBLISHED_METADATA = WORK / "inputs/metadata/04_umap_coordinates_metadata.csv.gz"
OUTPUT = WORK / "results/01_native_pipeline"

# Molecular sampling.  The reference and query pools are disjoint and exactly
# reconstruct the input count matrix.  U targets are only used to derive the
# binomial thinning fractions; all thinning calls receive sampling rates.
SEED = 20260819
REFERENCE_PROBABILITY = 0.5
U_MIN = 25.0
N_UMI_LEVELS = 12
N_UMI_REPLICATES = 3

# Shared single-cell preprocessing.
N_HVG = 2_000
N_CELLS = 5_868
PCA_COMPONENTS = 30
N_NEIGHBORS = 30

# Task representations.
CLUSTER_COUNT = 5
CLUSTER_RANK = CLUSTER_COUNT - 1
CLUSTER_N_INIT = 100
PSEUDOTIME_SPLINE_DF = 6
PSEUDOTIME_RANK = PSEUDOTIME_SPLINE_DF - 1
NETWORK_RANK = 8


def result_dir(step: str) -> Path:
    return OUTPUT / step
