#!/usr/bin/env python3
"""Prepare every annotated 16h T-cell raw count for Panel C."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import io, sparse


ROOT = Path("/n/holylabs/rongma_lab/Lab/scaling_law")
SOURCE = ROOT / "jingyuan" / "tcell_information_scaling" / "input" / "raw"
WORK = ROOT / "jingyuan/figure3_final_audit/02_mi_level_task_grid"
OUTPUT = WORK / "intermediate" / "02_panel_c_all_cells_16h"
HVG_SOURCE = WORK / "inputs/05_scscale_hvg_matrix/05_genes.csv.gz"

VIEWS = (
    ("low_16h", SOURCE / "stimulatedCells_lowlyActiveCD4_HVGs_processed.h5ad"),
    ("high_16h", SOURCE / "stimulatedCells_highlyActiveCD4_16h_HVGs_processed.h5ad"),
)
RAW_COUNTS = SOURCE / "phase2_data_qced_cells_cellCycleScored.mtx.gz"
RAW_CELLS = SOURCE / "phase2_data_qced_cells_cellCycleScored_cellMetadata.csv.gz"
RAW_GENES = SOURCE / "phase2_data_qced_cells_cellCycleScored_geneMetadata.csv.gz"
TIME_POINT = "16h"
CELL_TYPES = ("TN", "TCM", "TEM", "TEMRA")


def broad_cell_type(value: str) -> str | None:
    if value.startswith("TEMRA"):
        return "TEMRA"
    for prefix in ("TEM", "TCM", "TN"):
        if value.startswith(prefix):
            return prefix
    return None


def load_annotations() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    required = ["Cell_population", "Donor", "Sample_id", "Time_point", "Activation_level"]
    for view_name, path in VIEWS:
        dataset = ad.read_h5ad(path, backed="r")
        missing = sorted(set(required).difference(dataset.obs.columns))
        if missing:
            raise RuntimeError(f"{path.name} lacks required columns: {missing}")
        frame = dataset.obs[required].copy()
        frame.insert(0, "cell_id", dataset.obs_names.astype(str))
        frame = frame.loc[frame["Time_point"].astype(str) == TIME_POINT].copy()
        frame["annotation_view"] = view_name
        frames.append(frame)
        dataset.file.close()
    annotations = pd.concat(frames, ignore_index=True)
    if annotations["cell_id"].duplicated().any():
        raise RuntimeError("The two 16h annotation views contain duplicate cells")
    annotations["Cell_type"] = annotations["Cell_population"].astype(str).map(broad_cell_type)
    selected = annotations.loc[annotations["Cell_type"].isin(CELL_TYPES)].copy()
    selected = selected.sort_values(["Donor", "Cell_type", "annotation_view", "cell_id"])
    selected = selected.reset_index(drop=True)
    selected.insert(0, "panel_c_row", np.arange(len(selected), dtype=np.int64))
    if set(selected["Time_point"].astype(str)) != {TIME_POINT}:
        raise RuntimeError("Prepared annotations are not 16h-only")
    return selected


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    counts_path = OUTPUT / "02A_counts_2000_hvg.npz"
    metadata_path = OUTPUT / "02A_metadata.csv.gz"
    genes_path = OUTPUT / "02A_genes.csv.gz"
    manifest_path = OUTPUT / "02A_manifest.json"
    if all(path.is_file() for path in (counts_path, metadata_path, genes_path, manifest_path)):
        print("Uncapped all-cell 16h intermediate already exists; reusing it.", flush=True)
        return

    selected = load_annotations()
    inventory = pd.crosstab(
        selected["Donor"].astype(str), selected["Cell_type"].astype(str)
    ).reindex(columns=CELL_TYPES, fill_value=0)
    inventory.to_csv(OUTPUT / "02A_all_16h_donor_cell_counts.csv")

    raw_cells = pd.read_csv(RAW_CELLS, usecols=["index"], dtype={"index": str})
    row_lookup = pd.Series(np.arange(len(raw_cells), dtype=np.int64), index=raw_cells["index"])
    selected["source_row"] = selected["cell_id"].map(row_lookup)
    if selected["source_row"].isna().any():
        examples = selected.loc[selected["source_row"].isna(), "cell_id"].head().tolist()
        raise RuntimeError(f"Annotated cells missing from raw matrix metadata: {examples}")
    selected["source_row"] = selected["source_row"].astype(np.int64)

    raw_genes = pd.read_csv(RAW_GENES)
    hvg = pd.read_csv(HVG_SOURCE, dtype=str)["gene"]
    if hvg.nunique() != 2_000 or raw_genes["index"].duplicated().any():
        raise RuntimeError("The 2,000-HVG feature contract is not unique")
    gene_lookup = pd.Series(np.arange(len(raw_genes), dtype=np.int64), index=raw_genes["index"])
    gene_columns = hvg.map(gene_lookup)
    if gene_columns.isna().any():
        raise RuntimeError(f"HVGs absent from raw matrix: {hvg[gene_columns.isna()].tolist()[:8]}")
    gene_columns = gene_columns.astype(np.int64).to_numpy()

    print(f"Reading canonical raw matrix {RAW_COUNTS}", flush=True)
    with gzip.open(RAW_COUNTS, "rb") as handle:
        matrix = io.mmread(handle).astype(np.int32, copy=False).tocsr()
    expected_shape = (len(raw_cells), len(raw_genes))
    if matrix.shape != expected_shape:
        raise RuntimeError(f"Raw matrix shape {matrix.shape} != {expected_shape}")
    counts = matrix[selected["source_row"].to_numpy()][:, gene_columns].copy()
    del matrix
    counts.eliminate_zeros()
    if counts.shape != (len(selected), 2_000) or np.any(counts.data < 0):
        raise RuntimeError("Prepared all-cell 16h matrix is invalid")

    sparse.save_npz(counts_path, counts, compressed=True)
    selected.to_csv(metadata_path, index=False)
    pd.DataFrame({"gene": hvg}).to_csv(genes_path, index=False)

    totals = np.asarray(counts.sum(axis=1)).ravel()
    cell_type_totals = inventory.sum(axis=0)
    pair_donor_coverage = {
        f"{left}_vs_{right}": int(((inventory[left] > 0) & (inventory[right] > 0)).sum())
        for i, left in enumerate(CELL_TYPES)
        for right in CELL_TYPES[i + 1:]
    }
    manifest = {
        "source_views": [str(path) for _, path in VIEWS],
        "source_counts": str(RAW_COUNTS),
        "time_point": TIME_POINT,
        "selection": "all annotated 16h TN, TCM, TEM, and TEMRA cells; no cell cap",
        "n_cells": int(len(selected)),
        "n_donors": int(selected["Donor"].nunique()),
        "n_samples": int(selected["Sample_id"].nunique()),
        "cell_type_counts": {name: int(cell_type_totals[name]) for name in CELL_TYPES},
        "pair_donor_coverage": pair_donor_coverage,
        "n_hvg": int(counts.shape[1]),
        "nnz": int(counts.nnz),
        "median_hvg_umi": float(np.median(totals)),
        "mean_hvg_umi": float(np.mean(totals)),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
