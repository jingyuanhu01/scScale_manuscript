#!/usr/bin/env python3
"""03: Materialize the frozen three-donor all-gene testing count matrix."""

from __future__ import annotations

import gzip
import hashlib
import json

import numpy as np
import pandas as pd
from scipy import io, sparse

from pipeline_config import N_DONORS, OUTPUTS, RAW_CELLS, RAW_COUNTS, RAW_GENES


SELECTION = OUTPUTS / "02_three_donor_balanced/02_selected_cells.csv.gz"
OUTPUT = OUTPUTS / "03_testing_matrix"


def sha256(path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    counts_path = OUTPUT / "03_counts_all_genes.npz"
    metadata_path = OUTPUT / "03_metadata.csv.gz"
    genes_path = OUTPUT / "03_genes.csv"
    manifest_path = OUTPUT / "03_manifest.json"
    if all(path.is_file() for path in (counts_path, metadata_path, genes_path, manifest_path)):
        print("Step 03 outputs already exist; refusing to overwrite the frozen dataset.")
        return

    selected = pd.read_csv(SELECTION, dtype={"cell_id": str})
    n_cells = len(selected)
    if n_cells == 0 or selected["cell_id"].nunique() != n_cells:
        raise ValueError("Step 02 selection is empty or contains duplicate cells")
    if selected["Donor"].nunique() != N_DONORS:
        raise ValueError(f"Step 02 selection does not contain {N_DONORS} donors")
    if not np.array_equal(selected["testing_row"].to_numpy(), np.arange(n_cells)):
        raise ValueError("Step 02 testing_row is not a contiguous zero-based index")

    raw_cells = pd.read_csv(RAW_CELLS, usecols=["index"], dtype={"index": str})
    source_rows = selected["source_row"].to_numpy(dtype=np.int64)
    if source_rows.min() < 0 or source_rows.max() >= len(raw_cells):
        raise ValueError("At least one source_row falls outside the raw matrix")
    observed_ids = raw_cells.iloc[source_rows]["index"].to_numpy(dtype=str)
    if not np.array_equal(observed_ids, selected["cell_id"].to_numpy(dtype=str)):
        raise ValueError("Selected cell identifiers do not match their canonical source rows")

    genes = pd.read_csv(RAW_GENES)
    print(f"Reading canonical matrix {RAW_COUNTS}", flush=True)
    with gzip.open(RAW_COUNTS, "rb") as handle:
        matrix = io.mmread(handle)
    expected_shape = (len(raw_cells), len(genes))
    if matrix.shape != expected_shape:
        raise ValueError(f"Raw matrix shape {matrix.shape} != expected {expected_shape}")
    matrix = matrix.astype(np.int32, copy=False).tocsr()
    counts = matrix[source_rows].copy()
    del matrix
    counts.eliminate_zeros()
    if counts.shape != (n_cells, len(genes)):
        raise ValueError(f"Testing matrix has unexpected shape {counts.shape}")
    if np.any(counts.data < 0) or not np.allclose(counts.data, np.round(counts.data)):
        raise ValueError("Testing matrix is not nonnegative and integer-valued")

    sparse.save_npz(counts_path, counts, compressed=True)
    selected.to_csv(metadata_path, index=False)
    genes.to_csv(genes_path, index=False)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    detected = np.asarray((counts > 0).sum(axis=1)).ravel()
    manifest = {
        "source_counts": str(RAW_COUNTS),
        "source_cells": str(RAW_CELLS),
        "source_genes": str(RAW_GENES),
        "selection": str(SELECTION),
        "n_cells": int(counts.shape[0]),
        "n_genes": int(counts.shape[1]),
        "nnz": int(counts.nnz),
        "median_total_umi": float(np.median(totals)),
        "mean_total_umi": float(np.mean(totals)),
        "median_detected_genes": float(np.median(detected)),
        "n_donors": int(selected["Donor"].nunique()),
        "n_samples": int(selected["Sample_id"].nunique()),
        "counts_sha256": sha256(counts_path),
        "metadata_sha256": sha256(metadata_path),
        "genes_sha256": sha256(genes_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
