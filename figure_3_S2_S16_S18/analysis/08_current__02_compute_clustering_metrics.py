#!/usr/bin/env python3
"""02: Compare every fixed-K clustering with its molecular-reference partition."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from pipeline_config import METADATA, REPRESENTATION_RESULTS, result_dir


OUTPUT = result_dir("02_clustering_metrics")
ASSIGNMENTS = REPRESENTATION_RESULTS / "02_clustering_representations/02_cluster_assignments.csv.gz"
VIEW_MANIFEST = REPRESENTATION_RESULTS / "01_log_umi_views/01_view_manifest.csv"


def collapsed_cell_type(value: str) -> str:
    for label in ("TEMRA", "TEM", "TCM", "TN", "nTreg"):
        if str(value).startswith(label):
            return label
    return "Other"


def weighted_purity(clusters: np.ndarray, labels: np.ndarray) -> float:
    correct = 0
    for cluster in np.unique(clusters):
        values, counts = np.unique(labels[clusters == cluster], return_counts=True)
        del values
        correct += int(counts.max())
    return correct / len(clusters)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(VIEW_MANIFEST)
    cells = pd.read_csv(METADATA, dtype={"cell_id": str})
    cells["cell_type_collapsed"] = cells["Cell_population"].astype(str).map(collapsed_cell_type)
    assignments = pd.read_csv(ASSIGNMENTS, dtype={"cell_id": str})
    reference = assignments.loc[assignments["view_id"] == "molecular_reference", ["cell_id", "cluster"]]
    reference = reference.rename(columns={"cluster": "reference_cluster"})
    rows = []
    for _, view in manifest.iterrows():
        view_id = str(view["view_id"])
        query = assignments.loc[assignments["view_id"] == view_id, ["cell_id", "cluster"]]
        aligned = reference.merge(query, on="cell_id", validate="one_to_one").merge(
            cells[["cell_id", "cell_type_collapsed"]], on="cell_id", validate="one_to_one"
        )
        if len(aligned) != len(cells):
            raise ValueError(f"Incomplete clustering alignment for {view_id}")
        rows.append({
            **view.to_dict(),
            "adjusted_rand_index": adjusted_rand_score(aligned["reference_cluster"], aligned["cluster"]),
            "normalized_mutual_information": normalized_mutual_info_score(aligned["reference_cluster"], aligned["cluster"]),
            "cell_type_cluster_purity": weighted_purity(
                aligned["cluster"].to_numpy(), aligned["cell_type_collapsed"].to_numpy()
            ),
        })
        print(f"02 {view_id}: ARI={rows[-1]['adjusted_rand_index']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(OUTPUT / "02_clustering_metrics.csv", index=False)
    (OUTPUT / "02_manifest.json").write_text(json.dumps({
        "reference": "fixed molecular-reference K=5 k-means partition",
        "metrics": {
            "adjusted_rand_index": "ARI to molecular-reference partition",
            "normalized_mutual_information": "NMI to molecular-reference partition",
            "cell_type_cluster_purity": "weighted majority purity of collapsed biological cell type within query clusters",
        },
    }, indent=2) + "\n")
    (OUTPUT / "_SUCCESS").write_text("validated\n")


if __name__ == "__main__":
    main()
