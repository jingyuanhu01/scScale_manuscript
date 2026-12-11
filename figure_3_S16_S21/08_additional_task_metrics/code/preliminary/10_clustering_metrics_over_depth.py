#!/usr/bin/env python3
"""10: Common clustering metrics across the fixed UMI-depth series."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from sklearn.decomposition import PCA
from sklearn.metrics import (
    balanced_accuracy_score,
    normalized_mutual_info_score,
)
from sklearn.neighbors import kneighbors_graph
from statsmodels.nonparametric.smoothers_lowess import lowess

from pipeline_config import OUTPUTS


INPUT = OUTPUTS / "05_scscale_hvg_matrix"
METADATA = OUTPUTS / "03_testing_matrix" / "03_metadata.csv.gz"
MI_POINTS = OUTPUTS / "08_clustering_task" / "08_cell_type_mi_points.csv"
OUTPUT = OUTPUTS / "10_clustering_metrics"

RATES = (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30,
         0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
REFERENCE_PROBABILITY = 0.5
PCA_COMPONENTS = 30
N_CLUSTERS = 6
N_NEIGHBORS = 30
LOUVAIN_RESOLUTIONS = np.round(np.arange(0.10, 2.01, 0.05), 2)
LOWESS_FRACTION = 0.55
SEED = 20260819

INK = "#111827"
MUTED = "#64748B"
GRID = "#E5E7EB"
METRICS = {
    "normalized_mutual_information": {
        "label": "Louvain NMI",
        "color": "#2453D4",
        "marker": "o",
        "linestyle": "-",
    },
    "neighborhood_purity": {
        "label": "30-NN cell-type purity",
        "color": "#E87521",
        "marker": "s",
        "linestyle": "--",
    },
    "knn_balanced_accuracy": {
        "label": "30-NN balanced accuracy",
        "color": "#667A2F",
        "marker": "^",
        "linestyle": "-.",
    },
}


def collapsed_cell_type(cell_population: str) -> str:
    if cell_population.startswith("TEMRA"):
        return "TEMRA"
    if cell_population.startswith("TEM"):
        return "TEM"
    if cell_population.startswith("TCM"):
        return "TCM"
    if cell_population.startswith("TN"):
        return "TN"
    if cell_population.startswith("nTreg"):
        return "nTreg"
    return "Other"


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


def weighted_neighbor_graph(scores: np.ndarray) -> nx.Graph:
    distances = kneighbors_graph(
        scores, n_neighbors=N_NEIGHBORS, mode="distance",
        metric="cosine", include_self=False, n_jobs=-1,
    ).tocsr()
    positive = distances.data[distances.data > 0]
    scale = float(np.median(positive)) if positive.size else 1.0
    distances.data = np.exp(-distances.data / max(scale, 1e-12))
    weights = distances.maximum(distances.T)
    weights.setdiag(0)
    weights.eliminate_zeros()
    return nx.from_scipy_sparse_array(weights, edge_attribute="weight")


def neighborhood_purity(graph: nx.Graph, labels: np.ndarray) -> float:
    values: list[float] = []
    for node, neighbors in graph.adjacency():
        total = sum(float(edge["weight"]) for edge in neighbors.values())
        same = sum(
            float(edge["weight"])
            for neighbor, edge in neighbors.items()
            if labels[neighbor] == labels[node]
        )
        values.append(same / total if total > 0 else 0.0)
    return float(np.mean(values))


def neighbor_vote_predictions(graph: nx.Graph, labels: np.ndarray) -> np.ndarray:
    classes = np.unique(labels)
    predictions: list[str] = []
    for _, neighbors in graph.adjacency():
        votes = {label: 0.0 for label in classes}
        for neighbor, edge in neighbors.items():
            votes[labels[neighbor]] += float(edge["weight"])
        predictions.append(max(classes, key=lambda label: (votes[label], label)))
    return np.asarray(predictions)


def louvain_assignments(graph: nx.Graph, resolution: float, seed: int) -> np.ndarray:
    communities = nx.community.louvain_communities(
        graph, weight="weight", resolution=resolution,
        threshold=1e-7, seed=seed,
    )
    assignments = np.empty(graph.number_of_nodes(), dtype=np.int32)
    for cluster, members in enumerate(communities):
        assignments[np.fromiter(members, dtype=np.int64)] = cluster
    return assignments


def plot_metrics(long_metrics: pd.DataFrame, smooth: pd.DataFrame,
                 resolution: float) -> None:
    figure, axes = plt.subplots(3, 1, figsize=(8.8, 8.4), sharex=True)
    for axis, (metric, style) in zip(axes, METRICS.items()):
        observed = long_metrics.loc[long_metrics["metric"] == metric]
        fitted = smooth.loc[smooth["metric"] == metric]
        axis.plot(
            fitted["median_hvg_umi"], fitted["value"],
            color=style["color"], linewidth=2.3,
            linestyle=style["linestyle"], zorder=2,
        )
        axis.scatter(
            observed["median_hvg_umi"], observed["value"],
            s=42, marker=style["marker"], color=style["color"],
            edgecolor="white", linewidth=0.7, zorder=3,
        )
        observed_values = observed["value"].to_numpy()
        low = min(0.0, float(observed_values.min()))
        high = float(observed_values.max())
        padding = max(0.05 * (high - low), 0.005)
        axis.set_ylim(low - (padding if low < 0 else 0), high + padding)
        axis.set_ylabel(style["label"], fontsize=10.5, color=INK)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.tick_params(axis="both", labelsize=9, colors=INK)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_color(INK)
        axis.spines["bottom"].set_color(INK)
    axes[-1].set_xlim(0, 460)
    axes[-1].set_xlabel("Median query UMI per cell within 2,000 HVGs", fontsize=12)
    figure.suptitle(
        "Cell-type clustering metrics across RNA depth",
        x=0.105, y=0.975, ha="left", va="top",
        fontsize=17, fontweight="bold", color=INK,
    )
    figure.text(
        0.105, 0.915,
        f"Dots are observed; lines are LOWESS trends. Panels use metric-specific scales; Louvain resolution={resolution:g}",
        ha="left", va="top", fontsize=9.5, color=MUTED,
    )
    figure.tight_layout(rect=(0.02, 0.02, 0.99, 0.88), h_pad=0.8)
    figure.savefig(OUTPUT / "10_clustering_metrics_over_umi.png", dpi=300, facecolor="white")
    figure.savefig(OUTPUT / "10_clustering_metrics_over_umi.pdf", facecolor="white")
    plt.close(figure)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(INPUT / "05_counts_2000_hvg_genes_by_cells.mtx.gz", "rb") as handle:
        counts = mmread(handle).tocsr().T.astype(np.int32)
    cells = pd.read_csv(INPUT / "05_cells.csv.gz", dtype=str)["cell_id"]
    metadata = pd.read_csv(METADATA, dtype={"cell_id": str}).set_index("cell_id").reindex(cells)
    if counts.shape != (5_868, 2_000) or len(cells) != counts.shape[0]:
        raise ValueError("Unexpected count-matrix or cell-index shape")
    if metadata["Cell_population"].isna().any():
        raise ValueError("Cell_population is incomplete after cell alignment")
    populations = metadata["Cell_population"].astype(str)
    labels = populations.map(collapsed_cell_type).to_numpy()
    if np.unique(labels).size != N_CLUSTERS:
        raise ValueError("Expected exactly six collapsed cell-type labels")

    split_rng = np.random.default_rng(SEED)
    reference = counts.copy()
    reference.data = split_rng.binomial(
        reference.data, REFERENCE_PROBABILITY
    ).astype(np.int32)
    reference.eliminate_zeros()
    query_pool = (counts - reference).tocsr()
    query_pool.eliminate_zeros()
    if (reference + query_pool != counts).nnz:
        raise ValueError("Disjoint molecular views do not reconstruct the full matrix")

    mi_points = pd.read_csv(MI_POINTS)
    score_sets: list[np.ndarray] = []
    medians: list[float] = []
    seeds: list[int] = []
    for rate_index, rate in enumerate(RATES):
        seed = SEED + 10_000 * rate_index + 1
        query = thin_counts(query_pool, rate, seed)
        totals = np.asarray(query.sum(axis=1)).ravel()
        median_umi = float(np.median(totals))
        expected_median = float(
            mi_points.loc[
                np.isclose(mi_points["sampling_rate_of_query_pool"], rate),
                "median_hvg_umi",
            ].iloc[0]
        )
        if median_umi != expected_median:
            raise ValueError(
                f"Depth mismatch at rate {rate}: {median_umi} versus {expected_median}"
            )
        values = log_normalize_dense(query)
        scores = PCA(
            n_components=PCA_COMPONENTS,
            svd_solver="randomized",
            random_state=seed,
        ).fit_transform(values)
        score_sets.append(scores)
        medians.append(median_umi)
        seeds.append(seed)

    full_graph = weighted_neighbor_graph(score_sets[-1])
    resolution_rows: list[dict[str, float | int]] = []
    for resolution in LOUVAIN_RESOLUTIONS:
        candidate = louvain_assignments(full_graph, float(resolution), seeds[-1])
        resolution_rows.append({
            "resolution": float(resolution),
            "n_clusters_at_full_depth": int(np.unique(candidate).size),
        })
    resolution_audit = pd.DataFrame(resolution_rows)
    resolution_audit["cluster_count_error"] = (
        resolution_audit["n_clusters_at_full_depth"] - N_CLUSTERS
    ).abs()
    resolution_audit["distance_from_default_resolution"] = (
        resolution_audit["resolution"] - 1.0
    ).abs()
    selected_row = resolution_audit.sort_values(
        ["cluster_count_error", "distance_from_default_resolution", "resolution"]
    ).iloc[0]
    selected_resolution = float(selected_row["resolution"])
    if int(selected_row["n_clusters_at_full_depth"]) != N_CLUSTERS:
        raise RuntimeError("Resolution grid did not yield six full-depth clusters")
    resolution_audit["selected"] = np.isclose(
        resolution_audit["resolution"], selected_resolution
    )
    resolution_audit.to_csv(OUTPUT / "10_louvain_resolution_audit.csv", index=False)

    rows: list[dict[str, float | int]] = []
    assignments: list[pd.DataFrame] = []
    for rate, median_umi, seed, scores in zip(RATES, medians, seeds, score_sets):
        graph = full_graph if rate == 1.0 else weighted_neighbor_graph(scores)
        clusters = louvain_assignments(graph, selected_resolution, seed)
        predicted_types = neighbor_vote_predictions(graph, labels)

        row = {
            "sampling_rate_of_query_pool": rate,
            "median_hvg_umi": median_umi,
            "louvain_resolution": selected_resolution,
            "normalized_mutual_information": float(
                normalized_mutual_info_score(labels, clusters, average_method="arithmetic")
            ),
            "neighborhood_purity": neighborhood_purity(graph, labels),
            "knn_balanced_accuracy": float(
                balanced_accuracy_score(labels, predicted_types)
            ),
            "n_cells": int(len(labels)),
            "n_source_cell_types": int(np.unique(labels).size),
            "n_predicted_clusters": int(np.unique(clusters).size),
        }
        rows.append(row)
        assignments.append(pd.DataFrame({
            "cell_id": cells,
            "Cell_type": labels,
            "sampling_rate_of_query_pool": rate,
            "median_hvg_umi": median_umi,
            "louvain_resolution": selected_resolution,
            "louvain_cluster": clusters,
            "knn_predicted_cell_type": predicted_types,
        }))
        print(
            f"rate={rate:.3f} U={median_umi:g} "
            f"NMI={row['normalized_mutual_information']:.4f} "
            f"purity={row['neighborhood_purity']:.4f} "
            f"balanced_accuracy={row['knn_balanced_accuracy']:.4f} "
            f"clusters={row['n_predicted_clusters']}",
            flush=True,
        )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUTPUT / "10_clustering_metrics_wide.csv", index=False)
    pd.concat(assignments, ignore_index=True).to_csv(
        OUTPUT / "10_louvain_assignments.csv.gz", index=False
    )

    long_metrics = metrics.melt(
        id_vars=[
            "sampling_rate_of_query_pool", "median_hvg_umi", "n_cells",
            "n_source_cell_types", "n_predicted_clusters", "louvain_resolution",
        ],
        value_vars=list(METRICS),
        var_name="metric", value_name="value",
    )
    long_metrics["metric_label"] = long_metrics["metric"].map(
        {metric: style["label"] for metric, style in METRICS.items()}
    )
    long_metrics.to_csv(OUTPUT / "10_clustering_metrics_long.csv", index=False)

    smooth_rows: list[pd.DataFrame] = []
    for metric in METRICS:
        observed = long_metrics.loc[long_metrics["metric"] == metric].sort_values("median_hvg_umi")
        fitted = lowess(
            observed["value"], observed["median_hvg_umi"],
            frac=LOWESS_FRACTION, it=1, return_sorted=True,
        )
        smooth_rows.append(pd.DataFrame({
            "metric": metric,
            "metric_label": METRICS[metric]["label"],
            "median_hvg_umi": fitted[:, 0],
            "value": fitted[:, 1],
        }))
    smooth = pd.concat(smooth_rows, ignore_index=True)
    smooth.to_csv(OUTPUT / "10_clustering_metrics_lowess.csv", index=False)

    merged = metrics.merge(
        mi_points[["sampling_rate_of_query_pool", "I_empirical"]],
        on="sampling_rate_of_query_pool", validate="one_to_one",
    )
    correlations: list[dict[str, float | str]] = []
    for metric, style in METRICS.items():
        correlations.append({
            "metric": metric,
            "metric_label": style["label"],
            "pearson_with_empirical_cell_type_mi": float(
                merged[[metric, "I_empirical"]].corr(method="pearson").iloc[0, 1]
            ),
            "spearman_with_empirical_cell_type_mi": float(
                merged[[metric, "I_empirical"]].corr(method="spearman").iloc[0, 1]
            ),
        })
    pd.DataFrame(correlations).to_csv(
        OUTPUT / "10_metric_correlations_with_cell_type_mi.csv", index=False
    )

    plot_metrics(long_metrics, smooth, selected_resolution)
    manifest = {
        "target_label": "Cell_type_collapsed_from_Cell_population",
        "n_target_cell_types": N_CLUSTERS,
        "clustering": {
            "method": "NetworkX weighted Louvain",
            "input": "30-neighbor cosine graph of the first 30 independently fitted PCA scores",
            "resolution": selected_resolution,
            "resolution_selection": "closest to six clusters at full depth; ties closest to default resolution 1",
            "resolution_grid": [float(value) for value in LOUVAIN_RESOLUTIONS],
            "n_neighbors": N_NEIGHBORS,
        },
        "metrics": list(METRICS),
        "sampling_rates_of_query_pool": list(RATES),
        "n_thinning_replicates": 1,
        "lowess_fraction": LOWESS_FRACTION,
        "lowess_robustifying_iterations": 1,
        "cell_type_collapse": {
            "TN*": "TN", "TCM*": "TCM", "TEM*": "TEM",
            "TEMRA*": "TEMRA", "nTreg*": "nTreg", "otherwise": "Other",
        },
        "seed": SEED,
    }
    (OUTPUT / "10_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
