#!/usr/bin/env python3
"""04: Select full-data HVGs and save disjoint molecular-depth views."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


ROOT = Path("/n/holylabs/rongma_lab/Lab/scaling_law")
WORK = ROOT / "jingyuan/tcell_information_scaling"
INPUT = WORK / "outputs/03_prepared_matrix"
OUTPUT = WORK / "outputs/04_molecular_views"

FRACTIONS = (0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.85, 1.00)
REFERENCE_PROBABILITY = 0.5
N_HVG = 2_000
SEED = 20260813


def thin_counts(counts: sparse.csr_matrix, fraction: float, seed: int) -> sparse.csr_matrix:
    if fraction == 1:
        return counts.copy()
    rng = np.random.default_rng(seed)
    result = counts.copy()
    result.data = rng.binomial(result.data, fraction).astype(np.int32)
    result.eliminate_zeros()
    return result


def select_hvgs(counts: sparse.csr_matrix, genes: pd.DataFrame) -> np.ndarray:
    dataset = ad.AnnData(X=counts.astype(np.float32), var=genes.copy())
    sc.pp.normalize_total(dataset, target_sum=10_000)
    sc.pp.log1p(dataset)
    sc.pp.highly_variable_genes(dataset, flavor="seurat", n_top_genes=N_HVG)
    selected = np.flatnonzero(dataset.var["highly_variable"].to_numpy())
    if len(selected) != N_HVG:
        raise ValueError(f"Expected {N_HVG} HVGs, selected {len(selected)}")
    return selected


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    required = (
        OUTPUT / "04_reference_counts_all_genes.npz",
        OUTPUT / "04_query_pool_counts_all_genes.npz",
        OUTPUT / "04_hvg_indices.csv",
        OUTPUT / "04_subsampled_matrix_manifest.csv",
        OUTPUT / "04_manifest.json",
    )
    if all(path.is_file() for path in required):
        print("Step 04 is complete; reusing molecular views.")
        return

    counts = sparse.load_npz(INPUT / "03_tcell_counts_all_genes.npz").tocsr().astype(np.int32)
    genes = pd.read_csv(INPUT / "03_tcell_genes.csv")
    hvg_indices = select_hvgs(counts, genes)
    hvg_table = genes.iloc[hvg_indices].copy()
    hvg_table.insert(0, "gene_index", hvg_indices)
    hvg_table.to_csv(OUTPUT / "04_hvg_indices.csv", index=False)

    rng = np.random.default_rng(SEED)
    reference = counts.copy()
    reference.data = rng.binomial(reference.data, REFERENCE_PROBABILITY).astype(np.int32)
    reference.eliminate_zeros()
    query_pool = (counts - reference).tocsr()
    query_pool.eliminate_zeros()
    if (reference + query_pool != counts).nnz:
        raise ValueError("Disjoint molecular views do not reconstruct full counts")
    sparse.save_npz(OUTPUT / "04_reference_counts_all_genes.npz", reference, compressed=True)
    sparse.save_npz(OUTPUT / "04_query_pool_counts_all_genes.npz", query_pool, compressed=True)

    rows = []
    for fraction_index, fraction in enumerate(FRACTIONS):
        seed = SEED + 10_000 * fraction_index + 1
        query = thin_counts(query_pool, fraction, seed)
        filename = f"04_query_fraction_{fraction:.2f}_replicate_1.npz"
        sparse.save_npz(OUTPUT / filename, query, compressed=True)
        total = np.asarray(query.sum(axis=1)).ravel()
        hvg_total = np.asarray(query[:, hvg_indices].sum(axis=1)).ravel()
        rows.append({
            "fraction_of_query_pool": fraction,
            "replicate": 1,
            "seed": seed,
            "file": filename,
            "median_total_umi": float(np.median(total)),
            "median_hvg_umi": float(np.median(hvg_total)),
            "mean_total_umi": float(np.mean(total)),
            "zero_umi_cells": int(np.count_nonzero(total == 0)),
            "nnz": int(query.nnz),
        })
    pd.DataFrame(rows).to_csv(OUTPUT / "04_subsampled_matrix_manifest.csv", index=False)

    reference_total = np.asarray(reference.sum(axis=1)).ravel()
    query_total = np.asarray(query_pool.sum(axis=1)).ravel()
    manifest = {
        "seed": SEED,
        "reference_probability": REFERENCE_PROBABILITY,
        "split_rule": "reference ~ Binomial(full_count, 0.5); query_pool = full - reference",
        "n_cells": int(counts.shape[0]),
        "n_genes": int(counts.shape[1]),
        "n_hvg": int(len(hvg_indices)),
        "hvg_method": "Scanpy Seurat flavor on full-data log1p CP10K",
        "fractions": list(FRACTIONS),
        "reference_median_total_umi": float(np.median(reference_total)),
        "query_pool_median_total_umi": float(np.median(query_total)),
    }
    (OUTPUT / "04_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
