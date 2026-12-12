#!/usr/bin/env python3
"""05: Compute rank-20 PCA-subspace information across molecular depth."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA


ROOT = Path("/n/holylabs/rongma_lab/Lab/scaling_law")
WORK = ROOT / "jingyuan/tcell_information_scaling"
INPUT = WORK / "outputs/04_molecular_views"
OUTPUT = WORK / "outputs/05_pca_information"

FRACTIONS = (0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.85, 1.00)
N_REPLICATES = 5
N_NULL_PERMUTATIONS = 20
PCA_RANK = 20
SEED = 20260813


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


def pca_cell_subspace(counts: sparse.csr_matrix, seed: int) -> np.ndarray:
    values = log_normalize_dense(counts)
    model = PCA(n_components=PCA_RANK, svd_solver="randomized", random_state=seed)
    scores = model.fit_transform(values)
    scores -= scores.mean(axis=0, keepdims=True)
    q, _ = np.linalg.qr(scores, mode="reduced")
    return q[:, :PCA_RANK]


def subspace_information(query: np.ndarray, reference: np.ndarray) -> tuple[float, np.ndarray]:
    correlations = np.linalg.svd(query.T @ reference, compute_uv=False)
    gamma = np.clip(correlations**2, 0.0, 1.0 - 1e-12)
    return float(-0.5 * np.log1p(-gamma).sum()), correlations


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    required = (
        OUTPUT / "05_pca_information_points.csv",
        OUTPUT / "05_canonical_correlations.csv",
        OUTPUT / "05_config.json",
    )
    if all(path.is_file() for path in required):
        print("Step 05 is complete; reusing PCA information points.")
        return
    hvg_indices = pd.read_csv(INPUT / "04_hvg_indices.csv")["gene_index"].to_numpy()
    reference = sparse.load_npz(INPUT / "04_reference_counts_all_genes.npz").tocsr()[:, hvg_indices]
    query_pool = sparse.load_npz(INPUT / "04_query_pool_counts_all_genes.npz").tocsr()[:, hvg_indices]
    q_reference = pca_cell_subspace(reference, SEED)

    points = []
    canonical = []
    for fraction_index, fraction in enumerate(FRACTIONS):
        for replicate in range(1, N_REPLICATES + 1):
            seed = SEED + 10_000 * fraction_index + replicate
            query = thin_counts(query_pool, fraction, seed)
            q_query = pca_cell_subspace(query, seed)
            raw_information, correlations = subspace_information(q_query, q_reference)
            rng = np.random.default_rng(seed + 500_000)
            null = [
                subspace_information(q_query[rng.permutation(query.shape[0])], q_reference)[0]
                for _ in range(N_NULL_PERMUTATIONS)
            ]
            null_mean = float(np.mean(null))
            totals = np.asarray(query.sum(axis=1)).ravel()
            points.append({
                "fraction_of_query_pool": fraction,
                "replicate": replicate,
                "seed": seed,
                "median_hvg_umi": float(np.median(totals)),
                "mean_hvg_umi": float(np.mean(totals)),
                "zero_hvg_umi_cells": int(np.count_nonzero(totals == 0)),
                "pca_rank": PCA_RANK,
                "I_raw": raw_information,
                "I_null_mean": null_mean,
                "I_empirical": max(0.0, raw_information - null_mean),
            })
            for component, correlation in enumerate(correlations, 1):
                canonical.append({
                    "fraction_of_query_pool": fraction,
                    "replicate": replicate,
                    "component": component,
                    "canonical_correlation": float(correlation),
                })
            print(
                f"fraction={fraction:.2f} rep={replicate} "
                f"HVG_UMI={np.median(totals):.0f} I={points[-1]['I_empirical']:.3f}",
                flush=True,
            )

    pd.DataFrame(points).to_csv(OUTPUT / "05_pca_information_points.csv", index=False)
    pd.DataFrame(canonical).to_csv(OUTPUT / "05_canonical_correlations.csv", index=False)
    config = {
        "fractions": list(FRACTIONS),
        "n_replicates": N_REPLICATES,
        "n_null_permutations": N_NULL_PERMUTATIONS,
        "pca_rank": PCA_RANK,
        "n_hvg": int(len(hvg_indices)),
        "seed": SEED,
        "preprocessing": "fixed full-data HVGs; CP10K, log1p, independently fitted PCA",
        "information": "-0.5 sum log(1-rho_k^2), minus row-permutation null mean",
    }
    (OUTPUT / "05_config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
