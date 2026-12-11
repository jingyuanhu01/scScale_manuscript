#!/usr/bin/env python3
"""24: Published activation-pseudotime MI and UMAP panels across RNA depth."""

from __future__ import annotations

import gzip
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from patsy import dmatrix
from scipy import sparse
from scipy.io import mmread
from sklearn.decomposition import PCA

from pipeline_config import OUTPUTS


INPUT = OUTPUTS / "05_scscale_hvg_matrix"
PUBLISHED_METADATA = OUTPUTS / "04_basic_umap" / "04_umap_coordinates_metadata.csv.gz"
DEPTH_EMBEDDINGS = OUTPUTS / "08_clustering_task" / "08_depth_embeddings.csv.gz"
DEPTH_REFERENCE = OUTPUTS / "06_empirical_umi_points" / "06_empirical_umi_points.csv"
OUTPUT = OUTPUTS / "24_published_pseudotime_task"

RATES = (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30,
         0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
REFERENCE_PROBABILITY = 0.5
N_REPLICATES = 3
N_NULL_PERMUTATIONS = 100
PCA_RANK = 8
TASK_SPLINE_DF = 6
EXPECTED_TASK_RANK = TASK_SPLINE_DF - 1
SEED = 20260819

INK = "#111827"
MUTED = "#64748B"
LIGHT = "#E5E7EB"
CMAP = "viridis"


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


def orthonormal_basis(values: np.ndarray, expected_rank: int) -> tuple[np.ndarray, np.ndarray]:
    centered = np.asarray(values, dtype=np.float64)
    centered -= centered.mean(axis=0, keepdims=True)
    u, singular, _ = np.linalg.svd(centered, full_matrices=False)
    tolerance = max(centered.shape) * np.finfo(float).eps * singular[0]
    rank = int(np.count_nonzero(singular > tolerance))
    if rank != expected_rank:
        raise ValueError(f"Matrix rank is {rank}; expected {expected_rank}")
    return u[:, :rank], singular[:rank]


def subspace_information(left: np.ndarray, right: np.ndarray) -> tuple[float, np.ndarray]:
    correlations = np.linalg.svd(left.T @ right, compute_uv=False)
    gamma = np.clip(correlations ** 2, 0.0, 1.0 - 1e-12)
    return float(-0.5 * np.log1p(-gamma).sum()), correlations


def common_limits(embeddings: list[np.ndarray]) -> tuple[float, float, float, float]:
    combined = np.vstack(embeddings)
    x0, x1 = np.quantile(combined[:, 0], [0.002, 0.998])
    y0, y1 = np.quantile(combined[:, 1], [0.002, 0.998])
    xpad = 0.06 * max(x1 - x0, 1e-6)
    ypad = 0.06 * max(y1 - y0, 1e-6)
    return float(x0 - xpad), float(x1 + xpad), float(y0 - ypad), float(y1 + ypad)


def plot_umap_grid(
    embeddings: list[np.ndarray], medians: list[float], pseudotime: np.ndarray,
) -> None:
    limits = common_limits(embeddings)
    color_low, color_high = np.quantile(pseudotime, [0.01, 0.99])
    norm = Normalize(vmin=float(color_low), vmax=float(color_high), clip=True)
    order = np.random.default_rng(SEED + 24).permutation(len(pseudotime))

    figure, axes = plt.subplots(4, 4, figsize=(14.8, 14.7))
    for panel_index, axis in enumerate(axes.flat):
        if panel_index >= len(embeddings):
            axis.axis("off")
            continue
        coordinates = embeddings[panel_index]
        axis.scatter(
            coordinates[order, 0], coordinates[order, 1],
            c=pseudotime[order], cmap=CMAP, norm=norm,
            s=2.5, linewidths=0, alpha=0.86, rasterized=True,
        )
        axis.set_title(
            f"{medians[panel_index]:g} UMI/cell", loc="left",
            fontsize=10.5, fontweight="bold", color=INK,
        )
        axis.set_xlim(limits[0], limits[1])
        axis.set_ylim(limits[2], limits[3])
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)

    figure.suptitle(
        "RNA UMAP across depth — published activation pseudotime",
        x=0.03, y=0.988, ha="left", va="top",
        fontsize=18, fontweight="bold", color=INK,
    )
    figure.text(
        0.03, 0.958,
        "Independent RNA representations · frozen cell-level colors on one shared 1st–99th percentile scale · aligned to deepest view",
        ha="left", va="top", fontsize=9.5, color=MUTED,
    )
    figure.tight_layout(rect=(0.02, 0.09, 0.99, 0.945), h_pad=0.7, w_pad=0.5)
    color_axis = figure.add_axes([0.28, 0.040, 0.44, 0.014])
    scalar = mpl.cm.ScalarMappable(norm=norm, cmap=CMAP)
    colorbar = figure.colorbar(scalar, cax=color_axis, orientation="horizontal")
    colorbar.set_label("Published activation pseudotime", fontsize=9.5, color=INK)
    colorbar.ax.tick_params(labelsize=8, colors=MUTED, width=0.5)
    colorbar.outline.set_visible(False)
    figure.savefig(OUTPUT / "24_umap_published_pseudotime_grid.png", dpi=300, facecolor="white")
    figure.savefig(OUTPUT / "24_umap_published_pseudotime_grid.pdf", facecolor="white")
    plt.close(figure)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "axes.titlecolor": INK,
        "text.color": INK, "figure.facecolor": "white",
        "axes.facecolor": "white", "pdf.fonttype": 42,
    })

    with gzip.open(INPUT / "05_counts_2000_hvg_genes_by_cells.mtx.gz", "rb") as handle:
        counts = mmread(handle).tocsr().T.astype(np.int32)
    cells = pd.read_csv(INPUT / "05_cells.csv.gz", dtype={"cell_id": str})["cell_id"]
    published = pd.read_csv(PUBLISHED_METADATA, dtype={"cell_id": str}).set_index("cell_id")
    if counts.shape != (5_868, 2_000) or len(cells) != counts.shape[0]:
        raise ValueError(f"Unexpected count-matrix or cell-index shape: {counts.shape}")
    if cells.duplicated().any() or published.index.duplicated().any():
        raise ValueError("Cell identifiers are not unique")
    published = published.reindex(cells)
    pseudotime = pd.to_numeric(published["Activation_pseudotime"], errors="coerce").to_numpy()
    if not np.isfinite(pseudotime).all() or np.ptp(pseudotime) <= 0:
        raise ValueError("Published activation pseudotime is incomplete or constant")

    # A natural cubic spline represents the continuous published trajectory while
    # allowing nonlinear activation stages.  The frozen target has centered rank 5.
    spline = np.asarray(dmatrix(
        f"cr(pseudotime, df={TASK_SPLINE_DF}) - 1", {"pseudotime": pseudotime}
    ))
    q_task, task_singular = orthonormal_basis(spline, EXPECTED_TASK_RANK)
    basis_frame = pd.DataFrame({
        "cell_id": cells,
        "Activation_pseudotime": pseudotime,
        "Time_point": published["Time_point"].astype(str).to_numpy(),
        "Cell_type": published["Cell_type"].astype(str).to_numpy(),
    })
    for component in range(EXPECTED_TASK_RANK):
        basis_frame[f"task_basis_{component + 1}"] = q_task[:, component]
    basis_frame.to_csv(OUTPUT / "24_frozen_pseudotime_task_basis.csv.gz", index=False)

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

    point_rows: list[dict[str, float | int]] = []
    canonical_rows: list[dict[str, float | int]] = []
    replicate_one_depths: list[float] = []
    for rate_index, rate in enumerate(RATES):
        for replicate in range(1, N_REPLICATES + 1):
            seed = SEED + 10_000 * rate_index + replicate
            query = thin_counts(query_pool, rate, seed)
            totals = np.asarray(query.sum(axis=1)).ravel()
            values = log_normalize_dense(query)
            scores = PCA(
                n_components=PCA_RANK,
                svd_solver="randomized",
                random_state=seed,
            ).fit_transform(values)
            q_rna, _ = orthonormal_basis(scores, PCA_RANK)
            raw_information, correlations = subspace_information(q_rna, q_task)
            null_rng = np.random.default_rng(seed + 900_000)
            null_values = np.array([
                subspace_information(
                    q_rna, q_task[null_rng.permutation(len(q_task))]
                )[0]
                for _ in range(N_NULL_PERMUTATIONS)
            ])
            null_mean = float(np.mean(null_values))
            empirical = max(0.0, raw_information - null_mean)
            median_umi = float(np.median(totals))
            point_rows.append({
                "sampling_rate_of_query_pool": rate,
                "replicate": replicate,
                "seed": seed,
                "median_hvg_umi": median_umi,
                "mean_hvg_umi": float(np.mean(totals)),
                "zero_hvg_umi_cells": int(np.count_nonzero(totals == 0)),
                "rna_rank": PCA_RANK,
                "task_spline_df": TASK_SPLINE_DF,
                "task_matrix_rank": EXPECTED_TASK_RANK,
                "I_raw": raw_information,
                "I_null_mean": null_mean,
                "I_null_sd": float(np.std(null_values, ddof=1)),
                "I_empirical": empirical,
            })
            for component, correlation in enumerate(correlations, 1):
                canonical_rows.append({
                    "sampling_rate_of_query_pool": rate,
                    "replicate": replicate,
                    "median_hvg_umi": median_umi,
                    "component": component,
                    "canonical_correlation": float(correlation),
                })
            if replicate == 1:
                replicate_one_depths.append(median_umi)
            print(
                f"rate={rate:g} rep={replicate} U={median_umi:g} "
                f"I_pseudotime={empirical:.6f}", flush=True,
            )

    points = pd.DataFrame(point_rows)
    points.to_csv(OUTPUT / "24_published_pseudotime_mi_points.csv", index=False)
    pd.DataFrame(canonical_rows).to_csv(
        OUTPUT / "24_published_pseudotime_canonical_correlations.csv", index=False
    )

    established = pd.read_csv(DEPTH_REFERENCE)
    established = established[established["replicate"] == 1].sort_values(
        "sampling_rate_of_query_pool"
    )
    if not np.array_equal(
        np.asarray(replicate_one_depths), established["median_hvg_umi"].to_numpy()
    ):
        raise ValueError("Replicate-1 depths differ from the established UMI series")

    embeddings = pd.read_csv(DEPTH_EMBEDDINGS, dtype={"cell_id": str})
    umap_views: list[np.ndarray] = []
    umap_medians: list[float] = []
    for rate, expected_median in zip(RATES, replicate_one_depths):
        view = embeddings[np.isclose(embeddings["sampling_rate_of_query_pool"], rate)].copy()
        view = view.set_index("cell_id").reindex(cells)
        if view[["umap_1_aligned", "umap_2_aligned"]].isna().any().any():
            raise ValueError(f"UMAP coordinates are incomplete at rate {rate}")
        observed_median = float(view["median_hvg_umi"].iloc[0])
        if observed_median != expected_median:
            raise ValueError(f"UMAP depth differs from MI depth at rate {rate}")
        umap_views.append(view[["umap_1_aligned", "umap_2_aligned"]].to_numpy())
        umap_medians.append(observed_median)
    plot_umap_grid(umap_views, umap_medians, pseudotime)

    manifest = {
        "analysis": "RNA information about published activation pseudotime across depth",
        "published_target": "Activation_pseudotime from the source-study cell metadata",
        "target_missing_cells": int(np.count_nonzero(~np.isfinite(pseudotime))),
        "pseudotime_range": [float(np.min(pseudotime)), float(np.max(pseudotime))],
        "task_matrix": {
            "representation": "natural cubic regression spline of published pseudotime",
            "spline_df": TASK_SPLINE_DF,
            "centered_rank": EXPECTED_TASK_RANK,
            "singular_values": [float(value) for value in task_singular],
        },
        "sampling_rates_of_query_pool": list(RATES),
        "n_thinning_replicates_for_mi": N_REPLICATES,
        "umap_replicate": 1,
        "umap_source": "validated aligned independent embeddings from step 08",
        "umap_color_scale": "shared across panels; clipped to pseudotime 1st/99th percentiles",
        "disjoint_molecular_views": True,
        "reference_probability": REFERENCE_PROBABILITY,
        "rna_rank": PCA_RANK,
        "n_null_permutations": N_NULL_PERMUTATIONS,
        "seed": SEED,
    }
    (OUTPUT / "24_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
