#!/usr/bin/env python3
"""08: PCA/UMAP depth panels and empirical MI with the cell-type matrix."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.io import mmread
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA

from pipeline_config import OUTPUTS


INPUT = OUTPUTS / "05_scscale_hvg_matrix"
METADATA = OUTPUTS / "03_testing_matrix" / "03_metadata.csv.gz"
OUTPUT = OUTPUTS / "08_clustering_task"
UMAP_OUTPUT = OUTPUT / "umap_panels"

RATES = (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30,
         0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
REFERENCE_PROBABILITY = 0.5
PCA_RANK = 8
PCA_COMPONENTS = 30
N_NULL_PERMUTATIONS = 20
SEED = 20260819

INK = "#111827"
MUTED = "#64748B"
CELL_TYPE_COLORS = {
    "TN": "#2453D4",
    "TCM": "#2F9E61",
    "TEM": "#E87521",
    "TEMRA": "#C43C39",
    "nTreg": "#7851A9",
    "Other": "#6B7280",
}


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


def orthonormal_scores(scores: np.ndarray, rank: int) -> np.ndarray:
    centered = scores[:, :rank] - scores[:, :rank].mean(axis=0, keepdims=True)
    q, _ = np.linalg.qr(centered, mode="reduced")
    return q[:, :rank]


def subspace_information(query: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray]:
    correlations = np.linalg.svd(query.T @ target, compute_uv=False)
    gamma = np.clip(correlations**2, 0.0, 1.0 - 1e-12)
    return float(-0.5 * np.log1p(-gamma).sum()), correlations


def align_embedding(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    source = values - values.mean(axis=0, keepdims=True)
    target = reference - reference.mean(axis=0, keepdims=True)
    rotation, _ = orthogonal_procrustes(source, target)
    aligned = source @ rotation
    denominator = float(np.sum(aligned**2))
    scale = float(np.sum(aligned * target) / denominator) if denominator > 0 else 1.0
    return aligned * max(scale, 0.0)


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


def cell_type_palette(labels: pd.Series) -> dict[str, str]:
    observed = set(labels.unique())
    if observed != set(CELL_TYPE_COLORS):
        raise ValueError(f"Unexpected Cell_type labels: {sorted(observed)}")
    return {label: CELL_TYPE_COLORS[label] for label in CELL_TYPE_COLORS}


def scatter_panel(axis: plt.Axes, coordinates: np.ndarray, colors: np.ndarray,
                  title: str, limits: tuple[float, float, float, float]) -> None:
    order = np.random.default_rng(SEED).permutation(len(coordinates))
    axis.scatter(
        coordinates[order, 0], coordinates[order, 1], c=colors[order],
        s=2.4, linewidths=0, alpha=0.82, rasterized=True,
    )
    axis.set_title(title, fontsize=10, fontweight="bold", color=INK, loc="left")
    axis.set_xlim(limits[0], limits[1])
    axis.set_ylim(limits[2], limits[3])
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def common_limits(embeddings: list[np.ndarray]) -> tuple[float, float, float, float]:
    combined = np.vstack(embeddings)
    x0, x1 = np.quantile(combined[:, 0], [0.002, 0.998])
    y0, y1 = np.quantile(combined[:, 1], [0.002, 0.998])
    xpad = 0.06 * max(x1 - x0, 1e-6)
    ypad = 0.06 * max(y1 - y0, 1e-6)
    return float(x0 - xpad), float(x1 + xpad), float(y0 - ypad), float(y1 + ypad)


def add_shared_legend(figure: plt.Figure, palette: dict[str, str]) -> None:
    handles = [
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor=color,
               markeredgewidth=0, markersize=4.6, label=label)
        for label, color in palette.items()
    ]
    figure.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005),
        ncol=6, frameon=False, fontsize=8, handletextpad=0.25,
        columnspacing=0.8, labelspacing=0.35,
    )


def plot_grid(embeddings: list[np.ndarray], medians: list[float], colors: np.ndarray,
              palette: dict[str, str], stem: str, heading: str) -> None:
    limits = common_limits(embeddings)
    figure, axes = plt.subplots(4, 4, figsize=(14.8, 15.2))
    for index, axis in enumerate(axes.flat):
        if index >= len(embeddings):
            axis.axis("off")
            continue
        scatter_panel(axis, embeddings[index], colors, f"{medians[index]:g} UMI/cell", limits)
    figure.suptitle(heading, x=0.03, y=0.987, ha="left", va="top",
                    fontsize=18, fontweight="bold", color=INK)
    figure.text(
        0.03, 0.956,
        "Independent representations at each query depth; display orientation aligned to the deepest view",
        ha="left", va="top", fontsize=9.5, color=MUTED,
    )
    add_shared_legend(figure, palette)
    figure.tight_layout(rect=(0.02, 0.14, 0.99, 0.945), h_pad=0.7, w_pad=0.5)
    figure.savefig(OUTPUT / f"{stem}.png", dpi=300, facecolor="white")
    figure.savefig(OUTPUT / f"{stem}.pdf", facecolor="white")
    plt.close(figure)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    UMAP_OUTPUT.mkdir(parents=True, exist_ok=True)

    with gzip.open(INPUT / "05_counts_2000_hvg_genes_by_cells.mtx.gz", "rb") as handle:
        counts = mmread(handle).tocsr().T.astype(np.int32)
    cells = pd.read_csv(INPUT / "05_cells.csv.gz", dtype=str)["cell_id"]
    metadata = pd.read_csv(METADATA, dtype={"cell_id": str}).set_index("cell_id")
    if counts.shape != (5_868, 2_000) or len(cells) != counts.shape[0]:
        raise ValueError("Unexpected count-matrix or cell-index shape")
    metadata = metadata.reindex(cells)
    if metadata["Cell_population"].isna().any():
        raise ValueError("Cell_population is incomplete after cell alignment")
    labels = metadata["Cell_population"].astype(str).map(collapsed_cell_type)
    palette = cell_type_palette(labels)
    color_values = labels.map(palette).to_numpy()

    # Recreate the exact disjoint split used by step 06.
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

    label_matrix = pd.get_dummies(labels, dtype=float).to_numpy()
    label_matrix -= label_matrix.mean(axis=0, keepdims=True)
    label_u, label_s, _ = np.linalg.svd(label_matrix, full_matrices=False)
    label_tol = max(label_matrix.shape) * np.finfo(float).eps * label_s[0]
    q_label = label_u[:, label_s > label_tol]
    expected_label_rank = len(np.unique(labels)) - 1
    if q_label.shape[1] != expected_label_rank:
        raise RuntimeError(
            f"Centered one-hot label matrix has rank {q_label.shape[1]}, "
            f"expected {expected_label_rank}."
        )

    pca_embeddings: list[np.ndarray] = []
    umap_embeddings: list[np.ndarray] = []
    medians: list[float] = []
    point_rows: list[dict[str, float | int]] = []
    canonical_rows: list[dict[str, float | int]] = []
    embedding_rows: list[pd.DataFrame] = []

    for rate_index, rate in enumerate(RATES):
        seed = SEED + 10_000 * rate_index + 1
        query = thin_counts(query_pool, rate, seed)
        totals = np.asarray(query.sum(axis=1)).ravel()
        median_umi = float(np.median(totals))
        values = log_normalize_dense(query)
        pca = PCA(
            n_components=PCA_COMPONENTS,
            svd_solver="randomized",
            random_state=seed,
        )
        scores = pca.fit_transform(values)
        q_rna = orthonormal_scores(scores, PCA_RANK)
        raw_information, correlations = subspace_information(q_rna, q_label)
        null_rng = np.random.default_rng(seed + 700_000)
        null_values = [
            subspace_information(q_rna, q_label[null_rng.permutation(len(q_label))])[0]
            for _ in range(N_NULL_PERMUTATIONS)
        ]
        null_mean = float(np.mean(null_values))
        empirical_information = max(0.0, raw_information - null_mean)

        pca_xy = scores[:, :2].astype(np.float64)
        adata = ad.AnnData(X=scores[:, :PCA_COMPONENTS].astype(np.float32))
        sc.pp.neighbors(adata, n_neighbors=30, use_rep="X", metric="cosine", random_state=seed)
        sc.tl.umap(adata, min_dist=0.30, spread=1.0, random_state=seed)
        umap_xy = np.asarray(adata.obsm["X_umap"], dtype=np.float64)
        pca_embeddings.append(pca_xy)
        umap_embeddings.append(umap_xy)
        medians.append(median_umi)

        point_rows.append({
            "sampling_rate_of_query_pool": rate,
            "median_hvg_umi": median_umi,
            "mean_hvg_umi": float(np.mean(totals)),
            "zero_hvg_umi_cells": int(np.count_nonzero(totals == 0)),
            "rna_rank": PCA_RANK,
            "label_matrix_rank": int(q_label.shape[1]),
            "n_cell_types": int(labels.nunique()),
            "I_raw": raw_information,
            "I_null_mean": null_mean,
            "I_empirical": empirical_information,
        })
        for component, correlation in enumerate(correlations, 1):
            canonical_rows.append({
                "sampling_rate_of_query_pool": rate,
                "median_hvg_umi": median_umi,
                "component": component,
                "canonical_correlation": float(correlation),
            })
        embedding_rows.append(pd.DataFrame({
            "cell_id": cells,
            "Cell_type": labels.to_numpy(),
            "sampling_rate_of_query_pool": rate,
            "median_hvg_umi": median_umi,
            "pca_1_raw": pca_xy[:, 0],
            "pca_2_raw": pca_xy[:, 1],
            "umap_1_raw": umap_xy[:, 0],
            "umap_2_raw": umap_xy[:, 1],
        }))
        print(
            f"rate={rate:.3f} U={median_umi:g} I_cell_type={empirical_information:.4f}",
            flush=True,
        )

    pca_reference = pca_embeddings[-1]
    umap_reference = umap_embeddings[-1]
    pca_aligned = [align_embedding(values, pca_reference) for values in pca_embeddings]
    umap_aligned = [align_embedding(values, umap_reference) for values in umap_embeddings]

    for frame, pca_xy, umap_xy in zip(embedding_rows, pca_aligned, umap_aligned):
        frame["pca_1_aligned"] = pca_xy[:, 0]
        frame["pca_2_aligned"] = pca_xy[:, 1]
        frame["umap_1_aligned"] = umap_xy[:, 0]
        frame["umap_2_aligned"] = umap_xy[:, 1]

    plot_grid(
        pca_aligned, medians, color_values, palette,
        "08_pca_cell_type_grid",
        "PCA across RNA depth — colored by source cell type",
    )
    plot_grid(
        umap_aligned, medians, color_values, palette,
        "08_umap_cell_type_grid",
        "UMAP across RNA depth — colored by source cell type",
    )

    umap_limits = common_limits(umap_aligned)
    panel_index: list[dict[str, float | str]] = []
    for rate, median_umi, coordinates in zip(RATES, medians, umap_aligned):
        figure, axis = plt.subplots(figsize=(6.4, 5.4))
        scatter_panel(axis, coordinates, color_values, f"{median_umi:g} UMI/cell", umap_limits)
        figure.suptitle(
            "UMAP colored by source cell type", x=0.04, y=0.985,
            ha="left", va="top", fontsize=14, fontweight="bold", color=INK,
        )
        stem = f"08_umap_rate_{rate:.3f}".replace(".", "p")
        png = UMAP_OUTPUT / f"{stem}.png"
        pdf = UMAP_OUTPUT / f"{stem}.pdf"
        figure.tight_layout(rect=(0.02, 0.01, 0.99, 0.93))
        figure.savefig(png, dpi=300, facecolor="white")
        figure.savefig(pdf, facecolor="white")
        plt.close(figure)
        panel_index.append({
            "sampling_rate_of_query_pool": rate,
            "median_hvg_umi": median_umi,
            "png": str(png),
            "pdf": str(pdf),
        })

    pd.DataFrame(point_rows).to_csv(OUTPUT / "08_cell_type_mi_points.csv", index=False)
    pd.DataFrame(canonical_rows).to_csv(OUTPUT / "08_cell_type_canonical_correlations.csv", index=False)
    pd.concat(embedding_rows, ignore_index=True).to_csv(
        OUTPUT / "08_depth_embeddings.csv.gz", index=False
    )
    pd.DataFrame(panel_index).to_csv(OUTPUT / "08_umap_panel_index.csv", index=False)
    pd.DataFrame({
        "Cell_type": list(palette),
        "color": list(palette.values()),
        "cells": [int((labels == label).sum()) for label in palette],
    }).to_csv(OUTPUT / "08_cell_type_palette.csv", index=False)

    manifest = {
        "label": "Cell_type_collapsed_from_Cell_population",
        "n_labels": int(labels.nunique()),
        "label_missing_cells": int(labels.isna().sum()),
        "sampling_rates_of_query_pool": list(RATES),
        "n_thinning_replicates": 1,
        "disjoint_molecular_views": True,
        "reference_probability": REFERENCE_PROBABILITY,
        "rna_mi_rank": PCA_RANK,
        "label_matrix_rank": int(q_label.shape[1]),
        "n_null_permutations": N_NULL_PERMUTATIONS,
        "pca_components_for_visualization": PCA_COMPONENTS,
        "umap": {"neighbors": 30, "metric": "cosine", "min_dist": 0.30, "spread": 1.0},
        "display_alignment": "orthogonal Procrustes rotation/reflection plus global scale to deepest view",
        "cell_type_collapse": {
            "TN*": "TN", "TCM*": "TCM", "TEM*": "TEM",
            "TEMRA*": "TEMRA", "nTreg*": "nTreg", "otherwise": "Other",
        },
        "seed": SEED,
    }
    (OUTPUT / "08_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
