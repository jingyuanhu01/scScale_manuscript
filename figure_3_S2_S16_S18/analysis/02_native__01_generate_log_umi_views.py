#!/usr/bin/env python3
"""01: Materialize disjoint-reference and log-spaced query count views.

The full 2,000-HVG matrix is split molecule-by-molecule into an independent
reference pool and query pool.  The query-pool median defines U_max.  Twelve
target depths are logarithmically spaced from U_min=25 to U_max and converted
to exact binomial sampling fractions.  Three independent views are generated
at each non-reference fraction; the unthinned query pool is stored once.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread, mmwrite

from pipeline_config import (
    INPUT,
    N_CELLS,
    N_HVG,
    N_UMI_LEVELS,
    N_UMI_REPLICATES,
    REFERENCE_PROBABILITY,
    SEED,
    U_MIN,
    result_dir,
)


OUTPUT = result_dir("01_log_umi_views")
MATRICES = OUTPUT / "matrices"


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_mtx_gz(path: Path, matrix: sparse.spmatrix) -> None:
    with gzip.open(path, "wb") as handle:
        mmwrite(handle, matrix.tocoo(), field="integer", symmetry="general")


def thin_counts(counts: sparse.csr_matrix, rate: float, seed: int) -> sparse.csr_matrix:
    if np.isclose(rate, 1.0):
        return counts.copy()
    rng = np.random.default_rng(seed)
    thinned = counts.copy()
    thinned.data = rng.binomial(thinned.data, rate).astype(np.int32)
    thinned.eliminate_zeros()
    return thinned


def matrix_stats(matrix: sparse.csr_matrix) -> dict[str, float | int]:
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    return {
        "U": float(np.median(totals)),
        "mean_umi": float(np.mean(totals)),
        "total_umi": int(totals.sum()),
        "zero_umi_cells": int(np.count_nonzero(totals == 0)),
        "nnz": int(matrix.nnz),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    MATRICES.mkdir(parents=True, exist_ok=True)

    with gzip.open(INPUT / "05_counts_2000_hvg_genes_by_cells.mtx.gz", "rb") as handle:
        counts = mmread(handle).tocsr().T.astype(np.int32)
    cells = pd.read_csv(INPUT / "05_cells.csv.gz", dtype={"cell_id": str})
    genes = pd.read_csv(INPUT / "05_genes.csv.gz", dtype=str)
    if counts.shape != (N_CELLS, N_HVG):
        raise ValueError(f"Unexpected count-matrix shape: {counts.shape}")
    if len(cells) != N_CELLS or len(genes) != N_HVG:
        raise ValueError("Cell/gene indices do not match the count matrix")
    if cells["cell_id"].duplicated().any():
        raise ValueError("Cell identifiers are not unique")

    split_rng = np.random.default_rng(SEED)
    reference = counts.copy()
    reference.data = split_rng.binomial(
        reference.data, REFERENCE_PROBABILITY
    ).astype(np.int32)
    reference.eliminate_zeros()
    query_pool = (counts - reference).tocsr()
    query_pool.eliminate_zeros()
    difference = (reference + query_pool - counts).tocsr()
    difference.eliminate_zeros()
    if difference.nnz:
        raise RuntimeError("Reference and query pools do not reconstruct counts")

    reference_stats = matrix_stats(reference)
    query_stats = matrix_stats(query_pool)
    U_max = float(query_stats["U"])
    if not np.isfinite(U_max) or U_max <= U_MIN:
        raise ValueError(f"Query U_max={U_max} must exceed U_min={U_MIN}")
    target_U = np.geomspace(U_MIN, U_max, N_UMI_LEVELS)
    rates = target_U / U_max
    rates[-1] = 1.0

    cells.to_csv(OUTPUT / "01_cells.csv.gz", index=False)
    genes.to_csv(OUTPUT / "01_genes.csv.gz", index=False)
    reference_path = OUTPUT / "01_fixed_molecular_reference_genes_by_cells.mtx.gz"
    write_mtx_gz(reference_path, reference.T)

    rows: list[dict[str, object]] = []
    for rate_index, (target, rate) in enumerate(zip(target_U, rates), 1):
        is_anchor = bool(np.isclose(rate, 1.0))
        replicates = (1,) if is_anchor else range(1, N_UMI_REPLICATES + 1)
        for replicate in replicates:
            view_seed = SEED + rate_index * 100_003 + replicate * 1_009
            view = query_pool.copy() if is_anchor else thin_counts(query_pool, float(rate), view_seed)
            if (view > query_pool).nnz:
                raise RuntimeError("A thinned view exceeds its query pool")
            view_id = f"umi_{rate_index:02d}_rep_{replicate:02d}"
            path = MATRICES / f"{view_id}_genes_by_cells.mtx.gz"
            write_mtx_gz(path, view.T)
            rows.append({
                "view_id": view_id,
                "depth_index": rate_index,
                "target_U": float(target),
                "sampling_rate": float(rate),
                "umi_replicate": int(replicate),
                "seed": int(view_seed),
                "is_reference": is_anchor,
                "matrix_path": str(path.relative_to(OUTPUT)),
                "matrix_sha256": sha256(path),
                "n": N_CELLS,
                **matrix_stats(view),
            })
            print(
                f"{view_id}: target_U={target:.3f} rate={rate:.8f} "
                f"realized_U={rows[-1]['U']:.1f}",
                flush=True,
            )

    manifest = pd.DataFrame(rows)
    expected = (N_UMI_LEVELS - 1) * N_UMI_REPLICATES + 1
    if len(manifest) != expected or manifest["is_reference"].sum() != 1:
        raise RuntimeError("Unexpected number of UMI views")
    manifest.to_csv(OUTPUT / "01_view_manifest.csv", index=False)

    audit = {
        "analysis": "disjoint molecular reference plus log-spaced query UMI views",
        "input_shape_cells_by_genes": list(counts.shape),
        "split": {
            "reference_probability": REFERENCE_PROBABILITY,
            "seed": SEED,
            "exact_reconstruction": True,
            "reference": reference_stats,
            "query_pool": query_stats,
        },
        "depth_grid": {
            "U_min": U_MIN,
            "U_max_query_pool_median": U_max,
            "n_levels_including_anchor": N_UMI_LEVELS,
            "construction": "exp(seq(log(U_min), log(U_max), length.out=n_levels))",
            "sampling_rates": [float(value) for value in rates],
            "target_U": [float(value) for value in target_U],
            "non_anchor_replicates": N_UMI_REPLICATES,
            "anchor_replicates": 1,
        },
        "reference_matrix_sha256": sha256(reference_path),
        "n_materialized_query_views": len(manifest),
    }
    (OUTPUT / "01_manifest.json").write_text(json.dumps(audit, indent=2) + "\n")
    (OUTPUT / "_SUCCESS").write_text("validated\n")


if __name__ == "__main__":
    main()
