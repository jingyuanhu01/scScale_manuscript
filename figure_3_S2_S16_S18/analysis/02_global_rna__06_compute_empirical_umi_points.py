#!/usr/bin/env python3
"""06: Rank-8 empirical MI from disjoint molecular views across RNA depth."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from sklearn.decomposition import PCA

from pipeline_config import OUTPUTS


INPUT = OUTPUTS / "05_scscale_hvg_matrix"
OUTPUT = OUTPUTS / "06_empirical_umi_points"
RATES = (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30,
         0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
REFERENCE_PROBABILITY = 0.5
N_REPLICATES = 3
N_NULL_PERMUTATIONS = 20
PCA_RANK = 8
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
    information = float(-0.5 * np.log1p(-gamma).sum())
    return information, correlations


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    matrix_path = INPUT / "05_counts_2000_hvg_genes_by_cells.mtx.gz"
    with gzip.open(matrix_path, "rb") as handle:
        counts = mmread(handle).tocsr().T.astype(np.int32)
    if counts.shape != (5_868, 2_000):
        raise ValueError(f"Unexpected cells-by-genes shape: {counts.shape}")

    split_rng = np.random.default_rng(SEED)
    reference = counts.copy()
    reference.data = split_rng.binomial(
        reference.data, REFERENCE_PROBABILITY
    ).astype(np.int32)
    reference.eliminate_zeros()
    query_pool = (counts - reference).tocsr()
    query_pool.eliminate_zeros()
    if (reference + query_pool != counts).nnz:
        raise ValueError("Disjoint reference and query views do not reconstruct counts")

    q_reference = pca_cell_subspace(reference, SEED)
    points: list[dict[str, float | int]] = []
    canonical: list[dict[str, float | int]] = []

    for rate_index, rate in enumerate(RATES):
        for replicate in range(1, N_REPLICATES + 1):
            seed = SEED + 10_000 * rate_index + replicate
            query = thin_counts(query_pool, rate, seed)
            q_query = pca_cell_subspace(query, seed)
            raw_information, correlations = subspace_information(q_query, q_reference)

            null_rng = np.random.default_rng(seed + 500_000)
            null_values = [
                subspace_information(
                    q_query[null_rng.permutation(query.shape[0])], q_reference
                )[0]
                for _ in range(N_NULL_PERMUTATIONS)
            ]
            null_mean = float(np.mean(null_values))
            totals = np.asarray(query.sum(axis=1)).ravel()
            empirical = max(0.0, raw_information - null_mean)
            points.append({
                "sampling_rate_of_query_pool": rate,
                "replicate": replicate,
                "seed": seed,
                "median_hvg_umi": float(np.median(totals)),
                "mean_hvg_umi": float(np.mean(totals)),
                "zero_hvg_umi_cells": int(np.count_nonzero(totals == 0)),
                "I_raw": raw_information,
                "I_null_mean": null_mean,
                "I_empirical": empirical,
            })
            for component, correlation in enumerate(correlations, 1):
                canonical.append({
                    "sampling_rate_of_query_pool": rate,
                    "replicate": replicate,
                    "component": component,
                    "canonical_correlation": float(correlation),
                })
            print(
                f"rate={rate:.3f} rep={replicate} U={np.median(totals):.1f} "
                f"I_empirical={empirical:.4f}",
                flush=True,
            )

    points_frame = pd.DataFrame(points)
    points_frame.to_csv(OUTPUT / "06_empirical_umi_points.csv", index=False)
    pd.DataFrame(canonical).to_csv(OUTPUT / "06_canonical_correlations.csv", index=False)

    reference_totals = np.asarray(reference.sum(axis=1)).ravel()
    query_totals = np.asarray(query_pool.sum(axis=1)).ravel()
    manifest = {
        "source_matrix": str(matrix_path),
        "n_cells": int(counts.shape[0]),
        "n_hvg": int(counts.shape[1]),
        "rank": PCA_RANK,
        "sampling_rates_of_query_pool": list(RATES),
        "n_replicates": N_REPLICATES,
        "n_null_permutations": N_NULL_PERMUTATIONS,
        "seed": SEED,
        "reference_probability": REFERENCE_PROBABILITY,
        "split_rule": "reference ~ Binomial(full counts, 0.5); query pool = full - reference",
        "disjoint_views": True,
        "reference_median_hvg_umi": float(np.median(reference_totals)),
        "query_pool_median_hvg_umi": float(np.median(query_totals)),
        "information": "rank-8 empirical PCA subspace MI minus row-permutation null mean",
        "preprocessing": "independent PCA of log1p CP10K views",
    }
    (OUTPUT / "06_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
