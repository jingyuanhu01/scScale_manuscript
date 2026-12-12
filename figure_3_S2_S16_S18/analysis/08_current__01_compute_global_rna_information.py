#!/usr/bin/env python3
"""01: Compute empirical rank-8 global RNA information for every UMI view."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pipeline_config import (
    GLOBAL_RANK,
    N_NULL_PERMUTATIONS,
    REPRESENTATION_RESULTS,
    SEED,
    result_dir,
)


OUTPUT = result_dir("01_global_rna_information")
PCA = REPRESENTATION_RESULTS / "02_clustering_representations/pca"
VIEW_MANIFEST = REPRESENTATION_RESULTS / "01_log_umi_views/01_view_manifest.csv"


def load_basis(view_id: str) -> np.ndarray:
    bundle = np.load(PCA / f"{view_id}.npz", allow_pickle=False)
    scores = np.asarray(bundle["scores"], dtype=np.float64)
    scores -= scores.mean(axis=0, keepdims=True)
    u, singular, _ = np.linalg.svd(scores, full_matrices=False)
    if np.count_nonzero(singular > singular[0] * 1e-10) < GLOBAL_RANK:
        raise ValueError(f"{view_id} has insufficient PCA rank")
    return u[:, :GLOBAL_RANK]


def subspace_information(left: np.ndarray, right: np.ndarray) -> tuple[float, int]:
    canonical = np.linalg.svd(left.T @ right, compute_uv=False)
    canonical = np.clip(canonical[:GLOBAL_RANK], 0.0, 1.0 - 1e-12)
    information = float(-0.5 * np.log1p(-(canonical ** 2)).sum())
    effective_rank = int(np.count_nonzero(canonical > 1e-8))
    return information, effective_rank


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(VIEW_MANIFEST)
    reference = load_basis("molecular_reference")
    rows: list[dict[str, object]] = []
    for index, row in manifest.iterrows():
        view_id = str(row["view_id"])
        query = load_basis(view_id)
        observed, effective_rank = subspace_information(query, reference)
        rng = np.random.default_rng(SEED + 1_000_003 + index)
        null = np.array([
            subspace_information(query[rng.permutation(len(query))], reference)[0]
            for _ in range(N_NULL_PERMUTATIONS)
        ])
        rows.append({
            **row.to_dict(),
            "rank": GLOBAL_RANK,
            "I_raw": observed,
            "I_null_mean": float(null.mean()),
            "I_null_sd": float(null.std(ddof=1)),
            "I_empirical": max(0.0, observed - float(null.mean())),
            "r_eff": effective_rank,
        })
        print(f"01 {view_id}: I={rows[-1]['I_empirical']:.6f}", flush=True)

    points = pd.DataFrame(rows)
    points.to_csv(OUTPUT / "01_global_rna_information_points.csv", index=False)
    metadata = {
        "quantity": "permutation-null-corrected Gaussian subspace information",
        "representation": "independent rank-8 cell PCA subspaces of disjoint molecular reference/query views",
        "formula": "-0.5 * sum(log(1 - canonical_correlation^2))",
        "rank": GLOBAL_RANK,
        "null_permutations": N_NULL_PERMUTATIONS,
        "null_correction": "max(0, observed - mean entity-permutation null)",
        "depths": int(points["depth_index"].nunique()),
        "views": int(len(points)),
    }
    (OUTPUT / "01_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (OUTPUT / "_SUCCESS").write_text("validated\n")


if __name__ == "__main__":
    main()
