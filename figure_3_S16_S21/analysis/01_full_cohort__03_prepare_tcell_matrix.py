#!/usr/bin/env python3
"""03: Build a balanced all-time-point T-cell count matrix from raw counts."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import io, sparse


ROOT = Path("/n/holylabs/rongma_lab/Lab/scaling_law")
WORK = ROOT / "jingyuan/tcell_information_scaling"
RAW = WORK / "input/raw"
OUTPUT = WORK / "outputs/03_prepared_matrix"

SEED = 20260813
N_PER_GROUP = 1_000
STAGES = ("0h", "LA", "16h", "40h", "5d")
LINEAGES = ("TN", "TCM", "TEM", "TEMRA")
GROUPS = tuple(f"{lineage} {stage}" for stage in STAGES for lineage in LINEAGES)

VIEWS = (
    "restingCells_CD4only_HVGs_processed.h5ad",
    "stimulatedCells_lowlyActiveCD4_HVGs_processed.h5ad",
    "stimulatedCells_highlyActiveCD4_16h_HVGs_processed.h5ad",
    "stimulatedCells_highlyActiveCD4_40h_HVGs_processed.h5ad",
    "stimulatedCells_highlyActiveCD4_5d_HVGs_processed.h5ad",
)


def annotated_cells() -> pd.DataFrame:
    frames = []
    columns = [
        "Cell_population", "Cluster_id", "Cell_type", "Cell_state",
        "Time_point", "Activation_level", "Activation_pseudotime", "Donor",
        "Phase", "n_counts", "n_genes", "percent_mito",
    ]
    for filename in VIEWS:
        dataset = ad.read_h5ad(RAW / filename, backed="r")
        available = [column for column in columns if column in dataset.obs.columns]
        frame = dataset.obs[available].copy()
        frame.insert(0, "cell", dataset.obs_names.astype(str))
        frame["annotation_view"] = filename
        frames.append(frame)
        dataset.file.close()
    cells = pd.concat(frames, ignore_index=True)
    if cells["cell"].duplicated().any():
        raise ValueError("A cell occurs in more than one annotated view")
    return cells


def choose_cells(cells: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    selected = []
    for order, group in enumerate(GROUPS):
        pool = cells.loc[cells["Cell_population"].astype(str) == group].copy()
        if len(pool) < N_PER_GROUP:
            raise ValueError(f"{group} has only {len(pool):,} cells")
        # Random priorities preserve the natural donor mix without selecting on
        # expression, depth, cell cycle, or activation pseudotime.
        pool["selection_priority"] = rng.random(len(pool))
        chosen = pool.nsmallest(N_PER_GROUP, "selection_priority").copy()
        chosen["group_order"] = order
        chosen["lineage"] = group.rsplit(" ", 1)[0]
        chosen["activation_stage"] = group.rsplit(" ", 1)[1]
        selected.append(chosen)
    result = pd.concat(selected, ignore_index=True)
    return result.drop(columns="selection_priority")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    counts_path = OUTPUT / "03_tcell_counts_all_genes.npz"
    metadata_path = OUTPUT / "03_tcell_metadata.csv.gz"
    genes_path = OUTPUT / "03_tcell_genes.csv"
    manifest_path = OUTPUT / "03_manifest.json"
    if all(path.is_file() for path in (counts_path, metadata_path, genes_path, manifest_path)):
        print("Step 03 is complete; reusing the prepared matrix.")
        return

    annotated = annotated_cells()
    selected = choose_cells(annotated)
    raw_cells = pd.read_csv(
        RAW / "phase2_data_qced_cells_cellCycleScored_cellMetadata.csv.gz",
        usecols=["index"], dtype={"index": str},
    )
    if raw_cells["index"].duplicated().any():
        raise ValueError("Raw cell identifiers are not unique")
    row_lookup = pd.Series(np.arange(len(raw_cells), dtype=np.int64), index=raw_cells["index"])
    selected["source_row"] = selected["cell"].map(row_lookup)
    if selected["source_row"].isna().any():
        examples = selected.loc[selected["source_row"].isna(), "cell"].head().tolist()
        raise ValueError(f"Annotated cells missing from raw matrix metadata: {examples}")
    selected["source_row"] = selected["source_row"].astype(np.int64)

    genes = pd.read_csv(RAW / "phase2_data_qced_cells_cellCycleScored_geneMetadata.csv.gz")
    matrix_path = RAW / "phase2_data_qced_cells_cellCycleScored.mtx.gz"
    print(f"Reading {matrix_path}; this is the one expensive source conversion.", flush=True)
    with gzip.open(matrix_path, "rb") as handle:
        matrix = io.mmread(handle)
    if matrix.shape != (len(raw_cells), len(genes)):
        raise ValueError(f"Raw matrix shape {matrix.shape} does not match metadata")
    matrix = matrix.astype(np.int32, copy=False).tocsr()
    source_rows = selected["source_row"].to_numpy()
    counts = matrix[source_rows].copy()
    del matrix
    counts.eliminate_zeros()
    if not np.allclose(counts.data, np.round(counts.data)) or np.any(counts.data < 0):
        raise ValueError("Prepared matrix is not nonnegative integer-valued")

    sparse.save_npz(counts_path, counts, compressed=True)
    selected.to_csv(metadata_path, index=False)
    genes.to_csv(genes_path, index=False)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    group_counts = selected["Cell_population"].value_counts().reindex(GROUPS)
    manifest = {
        "source_matrix": str(matrix_path),
        "selection_seed": SEED,
        "groups": list(GROUPS),
        "n_per_group": N_PER_GROUP,
        "n_cells": int(counts.shape[0]),
        "n_genes": int(counts.shape[1]),
        "nnz": int(counts.nnz),
        "median_total_umi": float(np.median(totals)),
        "mean_total_umi": float(np.mean(totals)),
        "n_donors": int(selected["Donor"].nunique()),
        "group_counts": {str(k): int(v) for k, v in group_counts.items()},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
