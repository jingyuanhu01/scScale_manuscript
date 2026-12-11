#!/usr/bin/env python3
"""02: Generate fixed-K k-means clustering representations for every view."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from pipeline_config import (
    CLUSTER_COUNT,
    CLUSTER_N_INIT,
    CLUSTER_RANK,
    SEED,
    result_dir,
)
from representation_utils import (
    cluster_subspace,
    load_indices,
    load_manifest,
    load_molecular_reference,
    load_query_view,
    pca_scores,
    save_representation,
)


OUTPUT = result_dir("02_clustering_representations")
REPRESENTATIONS = OUTPUT / "representations"
PCA = OUTPUT / "pca"


def generate_assignments(
    counts,
    entity_ids: np.ndarray,
    view_id: str,
) -> tuple[np.ndarray, float, int]:
    scores = pca_scores(counts, SEED + 2_100)
    np.savez_compressed(
        PCA / f"{view_id}.npz",
        scores=scores,
        cell_id=np.asarray(entity_ids, dtype=str),
    )
    model = KMeans(
        n_clusters=CLUSTER_COUNT,
        n_init=CLUSTER_N_INIT,
        random_state=SEED + 2_200,
        algorithm="lloyd",
    ).fit(scores)
    assignments = model.labels_.astype(np.int32)
    if np.unique(assignments).size != CLUSTER_COUNT:
        raise ValueError(f"{view_id} did not produce all {CLUSTER_COUNT} clusters")
    return assignments, float(model.inertia_), int(model.n_iter_)


def save_cluster_representation(
    assignments: np.ndarray,
    entity_ids: np.ndarray,
    view_id: str,
    inertia: float,
    n_iter: int,
) -> dict[str, object]:
    basis, singular = cluster_subspace(assignments, CLUSTER_RANK)
    save_representation(REPRESENTATIONS / f"{view_id}.csv.gz", basis.T, entity_ids)
    return {
        "view_id": view_id,
        "n_clusters": int(np.unique(assignments).size),
        "cluster_rank": CLUSTER_RANK,
        "kmeans_inertia": inertia,
        "kmeans_iterations": n_iter,
        "min_cluster_cells": int(np.bincount(assignments).min()),
        "max_cluster_cells": int(np.bincount(assignments).max()),
        "singular_values": ";".join(str(float(value)) for value in singular),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPRESENTATIONS.mkdir(parents=True, exist_ok=True)
    PCA.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    cells, _ = load_indices()
    cell_ids = cells["cell_id"].astype(str).to_numpy()

    reference_counts = load_molecular_reference()
    clustering_by_view: dict[str, tuple[np.ndarray, float, int]] = {}
    clustering_by_view["molecular_reference"] = generate_assignments(
        reference_counts, cell_ids, "molecular_reference"
    )

    for _, row in manifest.iterrows():
        view_id = str(row["view_id"])
        clustering_by_view[view_id] = generate_assignments(
            load_query_view(row), cell_ids, view_id
        )
        assignments, inertia, n_iter = clustering_by_view[view_id]
        print(
            f"{view_id}: clusters={np.unique(assignments).size} "
            f"inertia={inertia:.6g} iterations={n_iter}",
            flush=True,
        )

    assignment_frames = []
    summary_rows = []
    for view_id, (assignments, inertia, n_iter) in clustering_by_view.items():
        summary_rows.append(save_cluster_representation(
            assignments, cell_ids, view_id, inertia, n_iter
        ))
        assignment_frames.append(pd.DataFrame({
            "view_id": view_id,
            "cell_id": cell_ids,
            "cluster": assignments,
        }))

    pd.DataFrame(summary_rows).to_csv(OUTPUT / "02_representation_summary.csv", index=False)
    pd.concat(assignment_frames, ignore_index=True).to_csv(
        OUTPUT / "02_cluster_assignments.csv.gz", index=False
    )
    config = {
        "representation": "centered cell subspace of fixed-K k-means one-hot membership",
        "cluster_count": CLUSTER_COUNT,
        "effective_rank": CLUSTER_RANK,
        "n_init": CLUSTER_N_INIT,
        "pca_components": 30,
        "k_fixed_before_view_generation": True,
        "labels_used_to_generate_representation": False,
        "algorithm_seed_frozen_across_views": True,
    }
    (OUTPUT / "02_manifest.json").write_text(json.dumps(config, indent=2) + "\n")
    (OUTPUT / "_SUCCESS").write_text("validated\n")


if __name__ == "__main__":
    main()
