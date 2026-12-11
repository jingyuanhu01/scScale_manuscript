#!/usr/bin/env python3
"""29: Prepare exact reference/query expression views for WGCNA preservation."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

from pipeline_config import OUTPUTS


INPUT = OUTPUTS / "05_scscale_hvg_matrix"
METADATA = OUTPUTS / "03_testing_matrix" / "03_metadata.csv.gz"
GRAPH_POINTS = OUTPUTS / "27_graph_spectral_mi" / "27_graph_spectral_mi_points.csv"
OUTPUT = OUTPUTS / "29_wgcna_input"

RATES = (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30,
         0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
REFERENCE_PROBABILITY = 0.5
REPLICATE = 1
SEED = 20260819


def thin_counts(counts: sparse.csr_matrix, fraction: float, seed: int) -> sparse.csr_matrix:
    if fraction == 1:
        return counts.copy()
    rng = np.random.default_rng(seed)
    result = counts.copy()
    result.data = rng.binomial(result.data, fraction).astype(np.int32)
    result.eliminate_zeros()
    return result


def log_normalize_dense(counts: sparse.csr_matrix) -> np.ndarray:
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    scale = np.zeros_like(totals)
    positive = totals > 0
    scale[positive] = 10_000.0 / totals[positive]
    normalized = sparse.diags(scale) @ counts.astype(np.float32)
    normalized.data = np.log1p(normalized.data)
    return normalized.toarray().astype(np.float32, copy=False)


def donor_standardize(values: np.ndarray, donors: np.ndarray) -> np.ndarray:
    standardized = np.zeros_like(values, dtype=np.float32)
    for donor in np.unique(donors):
        use = donors == donor
        block = values[use]
        mean = block.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = block.std(axis=0, ddof=1, dtype=np.float64).astype(np.float32)
        scale[~np.isfinite(scale) | (scale <= 0)] = 1.0
        standardized[use] = np.clip((block - mean) / scale, -10.0, 10.0)
    return standardized


def write_float32_matrix(path: Path, values: np.ndarray) -> str:
    values = np.asarray(values, dtype="<f4", order="C")
    values.tofile(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    binary_dir_value = os.environ.get("WGCNA_BINARY_DIR")
    if not binary_dir_value:
        raise RuntimeError("WGCNA_BINARY_DIR must point to the job-local temporary directory")
    binary_dir = Path(binary_dir_value)
    binary_dir.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    with gzip.open(INPUT / "05_counts_2000_hvg_genes_by_cells.mtx.gz", "rb") as handle:
        counts = mmread(handle).tocsr().T.astype(np.int32)
    cells = pd.read_csv(INPUT / "05_cells.csv.gz", dtype={"cell_id": str})["cell_id"]
    genes = pd.read_csv(INPUT / "05_genes.csv.gz", dtype=str)["gene"]
    metadata = pd.read_csv(METADATA, dtype={"cell_id": str}).set_index("cell_id").reindex(cells)
    if counts.shape != (5_868, 2_000) or len(cells) != counts.shape[0] or len(genes) != counts.shape[1]:
        raise ValueError("Unexpected input dimensions")
    if genes.duplicated().any() or genes.isna().any():
        raise ValueError("WGCNA requires complete unique gene identifiers")
    if metadata["Donor"].isna().any() or metadata.index.has_duplicates:
        raise ValueError("Donor metadata or cell identifiers are invalid")
    donors = metadata["Donor"].astype(str).to_numpy()

    split_rng = np.random.default_rng(SEED)
    reference = counts.copy()
    reference.data = split_rng.binomial(
        reference.data, REFERENCE_PROBABILITY
    ).astype(np.int32)
    reference.eliminate_zeros()
    query_pool = (counts - reference).tocsr()
    query_pool.eliminate_zeros()
    if (reference + query_pool != counts).nnz:
        raise ValueError("Disjoint molecular views do not reconstruct full counts")

    files = []
    reference_path = binary_dir / "reference_donor_standardized_f32.bin"
    reference_values = donor_standardize(log_normalize_dense(reference), donors)
    files.append({
        "view_name": "reference", "sampling_rate_of_query_pool": None,
        "replicate": 0, "median_hvg_umi": float(np.median(np.asarray(reference.sum(axis=1)).ravel())),
        "file": reference_path.name,
        "sha256": write_float32_matrix(reference_path, reference_values),
    })
    del reference_values

    established = pd.read_csv(GRAPH_POINTS)
    established = established[established["replicate"] == REPLICATE]
    for rate_index, rate in enumerate(RATES):
        seed = SEED + 10_000 * rate_index + REPLICATE
        query = thin_counts(query_pool, rate, seed)
        totals = np.asarray(query.sum(axis=1)).ravel()
        median_umi = float(np.median(totals))
        expected = established.loc[
            np.isclose(established["sampling_rate_of_query_pool"], rate)
        ].iloc[0]
        if median_umi != float(expected["median_hvg_umi"]):
            raise ValueError(f"Depth mismatch at rate {rate}")
        path = binary_dir / f"query_rate_{rate_index + 1:02d}_f32.bin"
        values = donor_standardize(log_normalize_dense(query), donors)
        files.append({
            "view_name": f"query_{rate_index + 1:02d}",
            "sampling_rate_of_query_pool": rate,
            "replicate": REPLICATE,
            "median_hvg_umi": median_umi,
            "file": path.name,
            "sha256": write_float32_matrix(path, values),
        })
        del values
        print(f"prepared rate={rate:g} U={median_umi:g}", flush=True)

    pd.DataFrame({"cell_id": cells, "Donor": donors}).to_csv(
        OUTPUT / "29_cells.csv.gz", index=False
    )
    pd.DataFrame({"gene": genes}).to_csv(OUTPUT / "29_genes.csv.gz", index=False)
    manifest = {
        "binary_directory": str(binary_dir),
        "binary_layout": "little-endian float32, C row-major, cells x genes",
        "n_cells": int(counts.shape[0]), "n_genes": int(counts.shape[1]),
        "preprocessing": "log1p(CP10K), then gene-wise standardization within donor",
        "reference_probability": REFERENCE_PROBABILITY,
        "rates": list(RATES), "replicate": REPLICATE,
        "files": files, "seed": SEED,
    }
    (OUTPUT / "29_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
