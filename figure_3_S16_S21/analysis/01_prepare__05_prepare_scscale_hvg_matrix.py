#!/usr/bin/env python3
"""05: Export the frozen 2,000-HVG raw-count matrix for scScale."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite

from pipeline_config import OUTPUTS


INPUT = OUTPUTS / "04_basic_umap" / "04_selected_three_donors_umap.h5ad"
OUTPUT = OUTPUTS / "05_scscale_hvg_matrix"
N_HVG = 2_000


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def strings(dataset: h5py.Dataset) -> list[str]:
    return [value.decode() if isinstance(value, bytes) else str(value) for value in dataset[:]]


def dataframe_index(handle: h5py.File, group_name: str) -> list[str]:
    group = handle[group_name]
    key = group.attrs.get("_index")
    if isinstance(key, bytes):
        key = key.decode()
    if not key or key not in group:
        raise KeyError(f"{group_name} dataframe does not declare a readable _index")
    return strings(group[str(key)])


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with h5py.File(INPUT, "r") as handle:
        group = handle["layers/counts"]
        shape = tuple(int(value) for value in group.attrs["shape"])
        counts = sparse.csr_matrix(
            (group["data"][:], group["indices"][:], group["indptr"][:]),
            shape=shape,
        ).astype(np.int32)
        cell_ids = dataframe_index(handle, "obs")
        genes = dataframe_index(handle, "var")

    if counts.shape != (5_868, N_HVG):
        raise ValueError(f"Unexpected selected count-matrix shape: {counts.shape}")
    if len(set(cell_ids)) != len(cell_ids) or len(set(genes)) != len(genes):
        raise ValueError("Cell or gene identifiers are not unique")
    if counts.min() < 0 or np.any(counts.data != np.floor(counts.data)):
        raise ValueError("scScale input must contain nonnegative integer counts")

    matrix_path = OUTPUT / "05_counts_2000_hvg_genes_by_cells.mtx.gz"
    with gzip.open(matrix_path, "wb", compresslevel=6) as handle:
        mmwrite(handle, counts.T.tocoo(), field="integer", symmetry="general")
    pd.DataFrame({"gene": genes}).to_csv(OUTPUT / "05_genes.csv.gz", index=False)
    pd.DataFrame({"cell_id": cell_ids}).to_csv(OUTPUT / "05_cells.csv.gz", index=False)

    cell_umi = np.asarray(counts.sum(axis=1)).ravel()
    manifest = {
        "source_h5ad": str(INPUT),
        "source_layer": "counts",
        "orientation": "genes_by_cells",
        "n_cells": int(counts.shape[0]),
        "n_hvg": int(counts.shape[1]),
        "nnz": int(counts.nnz),
        "total_hvg_umi": int(cell_umi.sum()),
        "median_hvg_umi_per_cell": float(np.median(cell_umi)),
        "mean_hvg_umi_per_cell": float(np.mean(cell_umi)),
        "zero_hvg_umi_cells": int(np.count_nonzero(cell_umi == 0)),
        "matrix_sha256": sha256(matrix_path),
        "feature_contract": "The exact 2,000 donor-aware HVGs frozen in step 04",
    }
    (OUTPUT / "05_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
