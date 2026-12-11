#!/usr/bin/env python3
"""Panel B: cell-type UMAPs selected by fractions of full-depth fitted MI."""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.io import mmread
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA

from main_figure_config import INFORMATION_FRACTIONS


ROOT = Path("/n/holylabs/rongma_lab/Lab/scaling_law")
VALIDATION = ROOT / "jingyuan/figure3_final_audit/02_mi_level_task_grid"
SOURCE_OUTPUTS = VALIDATION / "inputs"
WORK = ROOT / "jingyuan/figure3_final_audit/02_mi_level_task_grid"
OUTPUT = WORK / "results" / "01_clustering"
GLOBAL_MI_OUTPUT = ROOT / "jingyuan/figure3_final_audit/01_information_scaling/inputs/global_rna"

COUNT_MATRIX = SOURCE_OUTPUTS / "05_scscale_hvg_matrix" / "05_counts_2000_hvg_genes_by_cells.mtx.gz"
CELL_INDEX = SOURCE_OUTPUTS / "05_scscale_hvg_matrix" / "05_cells.csv.gz"
METADATA = SOURCE_OUTPUTS / "03_testing_matrix" / "03_metadata.csv.gz"
FIT_SCRIPT = Path(__file__).resolve().with_name("01_panel_b_fit_four_class_mi.R")

RATES = (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30,
         0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
REFERENCE_PROBABILITY = 0.5
PCA_RANK = 8
PCA_COMPONENTS = 30
N_NULL_PERMUTATIONS = 20
SEED = 20260819
UMAP_POINT_SIZE = 9.36

INK = "#111827"
TIME_ORDER = ("0h", "16h", "40h", "5d")
CELL_TYPE_TIME_COLORS = {
    "TN": {"0h": "#9ECAE1", "16h": "#6BAED6", "40h": "#3182BD", "5d": "#08519C"},
    "TCM": {"0h": "#A1D99B", "16h": "#74C476", "40h": "#31A354", "5d": "#006D2C"},
    "TEM": {"0h": "#FDBE85", "16h": "#FD8D3C", "40h": "#E6550D", "5d": "#A63603"},
    "TEMRA": {"0h": "#CBC9E2", "16h": "#9E9AC8", "40h": "#756BB1", "5d": "#54278F"},
    "nTreg": {"0h": "#FBB4B9", "16h": "#F768A1", "40h": "#C51B8A", "5d": "#7A0177"},
}


def mi_cell_type(value: str) -> str:
    if value.startswith("TEMRA"):
        return "Other"
    for prefix in ("TEM", "TCM", "TN"):
        if value.startswith(prefix):
            return prefix
    return "Other"


def display_cell_type(value: str) -> str:
    if value.startswith("TEMRA"):
        return "TEMRA"
    if value.startswith("nTreg"):
        return "nTreg"
    for prefix in ("TEM", "TCM", "TN"):
        if value.startswith(prefix):
            return prefix
    return "Other"


def thin_counts(counts: sparse.csr_matrix, fraction: float, seed: int) -> sparse.csr_matrix:
    if np.isclose(fraction, 1.0):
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


def subspace_information(query: np.ndarray, target: np.ndarray) -> float:
    correlations = np.linalg.svd(query.T @ target, compute_uv=False)
    gamma = np.clip(correlations**2, 0.0, 1.0 - 1e-12)
    return float(-0.5 * np.log1p(-gamma).sum())


def align_embedding(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    source = values - values.mean(axis=0, keepdims=True)
    target = reference - reference.mean(axis=0, keepdims=True)
    rotation, _ = orthogonal_procrustes(source, target)
    aligned = source @ rotation
    denominator = float(np.sum(aligned**2))
    scale = float(np.sum(aligned * target) / denominator) if denominator > 0 else 1.0
    return aligned * max(scale, 0.0)


def common_limits(embeddings: list[np.ndarray]) -> tuple[float, float, float, float]:
    combined = np.vstack(embeddings)
    x0, x1 = np.quantile(combined[:, 0], [0.002, 0.998])
    y0, y1 = np.quantile(combined[:, 1], [0.002, 0.998])
    xpad = 0.06 * max(x1 - x0, 1e-6)
    ypad = 0.06 * max(y1 - y0, 1e-6)
    return float(x0 - xpad), float(x1 + xpad), float(y0 - ypad), float(y1 + ypad)


def draw_umap(axis: plt.Axes, coordinates: np.ndarray, labels: np.ndarray,
              time_points: np.ndarray,
              limits: tuple[float, float, float, float]) -> None:
    displayed = np.isin(labels, tuple(CELL_TYPE_TIME_COLORS))
    coordinates = coordinates[displayed]
    labels = labels[displayed]
    time_points = time_points[displayed]
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(coordinates))
    point_colors = [
        CELL_TYPE_TIME_COLORS[label][time_point]
        for label, time_point in zip(labels, time_points)
    ]
    axis.scatter(
        coordinates[order, 0], coordinates[order, 1],
        c=np.asarray(point_colors)[order], marker="o", s=UMAP_POINT_SIZE,
        linewidths=0, alpha=1.0, rasterized=True,
    )
    axis.set_xlim(limits[0], limits[1])
    axis.set_ylim(limits[2], limits[3])
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def save_legend() -> None:
    figure, axis = plt.subplots(figsize=(1.10, 1.62))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    column_positions = np.array([0.10, 0.255, 0.41, 0.565])
    row_positions = np.array([0.72, 0.585, 0.45, 0.315, 0.18])
    for x, time_point in zip(column_positions, TIME_ORDER):
        axis.text(x, 0.87, time_point,
                  ha="center", va="center", fontsize=4.3,
                  fontweight="bold", color=INK)
    for y, cell_type in zip(row_positions, CELL_TYPE_TIME_COLORS):
        axis.text(0.68, y, cell_type, ha="left", va="center",
                  fontsize=6.5, color=INK)
        for x, time_point in zip(column_positions, TIME_ORDER):
            axis.scatter(
                x, y, s=22,
                color=CELL_TYPE_TIME_COLORS[cell_type][time_point],
                linewidths=0,
            )
    axis.axis("off")
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    figure.savefig(OUTPUT / "01B_cell_type_time_legend.png", dpi=400,
                   bbox_inches="tight", pad_inches=0, facecolor="white")
    figure.savefig(OUTPUT / "01B_cell_type_time_legend.pdf",
                   bbox_inches="tight", pad_inches=0, facecolor="white")
    plt.close(figure)


def save_umaps_from_coordinates() -> None:
    coordinates = pd.read_csv(OUTPUT / "01B_umap_coordinates.csv.gz")
    frames = [
        frame.copy()
        for _, frame in coordinates.groupby("level_index", sort=True)
    ]
    embeddings = [
        frame[["umap_1_aligned", "umap_2_aligned"]].to_numpy()
        for frame in frames
    ]
    limits = common_limits(embeddings)
    for frame, embedding in zip(frames, embeddings):
        information_fraction = float(
            frame["target_information_fraction_of_full_depth"].iloc[0]
        )
        tag = f"f{int(round(100 * information_fraction)):03d}"
        figure, axis = plt.subplots(figsize=(4.6, 4.1))
        draw_umap(
            axis,
            embedding,
            frame["Cell_type"].to_numpy(),
            frame["Time_point"].to_numpy(),
            limits,
        )
        figure.tight_layout(pad=0.05)
        figure.savefig(OUTPUT / f"01B_umap_{tag}_clean.png", dpi=600, facecolor="white")
        figure.savefig(OUTPUT / f"01B_umap_{tag}_clean.pdf", facecolor="white")
        plt.close(figure)


def main() -> None:
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    OUTPUT.mkdir(parents=True)

    with gzip.open(COUNT_MATRIX, "rb") as handle:
        counts = mmread(handle).tocsr().T.astype(np.int32)
    cells = pd.read_csv(CELL_INDEX, dtype=str)["cell_id"]
    metadata = pd.read_csv(METADATA, dtype={"cell_id": str}).set_index("cell_id").reindex(cells)
    if counts.shape != (5_868, 2_000) or metadata["Cell_population"].isna().any():
        raise RuntimeError("Unexpected source matrix or incomplete metadata")
    source_populations = metadata["Cell_population"].astype(str)
    mi_labels = source_populations.map(mi_cell_type)
    mi_labels.name = "MI_cell_type"
    display_labels = source_populations.map(display_cell_type)
    display_labels.name = "Cell_type"
    if set(mi_labels.unique()) != {"TN", "TCM", "TEM", "Other"}:
        raise RuntimeError("Unexpected MI cell-type labels")
    if set(display_labels.unique()) != set(CELL_TYPE_TIME_COLORS) | {"Other"}:
        raise RuntimeError("Unexpected display cell-type labels")
    time_points = metadata["Time_point"].astype(str)
    if set(time_points.unique()) != set(TIME_ORDER):
        raise RuntimeError("Unexpected time-point labels")
    display_label_values = display_labels.to_numpy()
    time_values = time_points.to_numpy()
    cell_counts = pd.crosstab(display_labels, time_points).reindex(
        index=list(CELL_TYPE_TIME_COLORS), columns=list(TIME_ORDER), fill_value=0
    )
    cell_counts["Total"] = cell_counts.sum(axis=1)
    cell_counts["Percent"] = 100.0 * cell_counts["Total"] / len(display_labels)
    cell_counts.to_csv(OUTPUT / "01B_cell_counts_by_type_time.csv")

    split_rng = np.random.default_rng(SEED)
    reference = counts.copy()
    reference.data = split_rng.binomial(reference.data, REFERENCE_PROBABILITY).astype(np.int32)
    reference.eliminate_zeros()
    query_pool = (counts - reference).tocsr()
    query_pool.eliminate_zeros()
    if (reference + query_pool != counts).nnz:
        raise RuntimeError("Disjoint molecular split does not reconstruct source counts")

    label_matrix = pd.get_dummies(mi_labels, dtype=float).to_numpy()
    label_matrix -= label_matrix.mean(axis=0, keepdims=True)
    label_u, label_s, _ = np.linalg.svd(label_matrix, full_matrices=False)
    tolerance = max(label_matrix.shape) * np.finfo(float).eps * label_s[0]
    q_label = label_u[:, label_s > tolerance]
    if q_label.shape[1] != 3:
        raise RuntimeError(f"Expected four-class label rank 3, got {q_label.shape[1]}")

    scan_rows = []
    for rate_index, rate in enumerate(RATES):
        seed = SEED + 10_000 * rate_index + 1
        query = thin_counts(query_pool, rate, seed)
        totals = np.asarray(query.sum(axis=1)).ravel()
        values = log_normalize_dense(query)
        pca = PCA(n_components=PCA_COMPONENTS, svd_solver="randomized", random_state=seed)
        scores = pca.fit_transform(values)
        q_rna = orthonormal_scores(scores, PCA_RANK)
        raw_information = subspace_information(q_rna, q_label)
        null_rng = np.random.default_rng(seed + 700_000)
        null_mean = float(np.mean([
            subspace_information(q_rna, q_label[null_rng.permutation(len(q_label))])
            for _ in range(N_NULL_PERMUTATIONS)
        ]))
        scan_rows.append({
            "sampling_rate_of_query_pool": rate,
            "median_hvg_umi": float(np.median(totals)),
            "mean_hvg_umi": float(np.mean(totals)),
            "zero_hvg_umi_cells": int(np.count_nonzero(totals == 0)),
            "rna_rank": PCA_RANK,
            "label_matrix_rank": int(q_label.shape[1]),
            "n_cell_types": int(mi_labels.nunique()),
            "I_raw": raw_information,
            "I_null_mean": null_mean,
            "I_empirical": max(0.0, raw_information - null_mean),
        })
        print(
            f"scan rate={rate:.3f} U={np.median(totals):g} "
            f"I_emp={scan_rows[-1]['I_empirical']:.4f}",
            flush=True,
        )
    points = pd.DataFrame(scan_rows).sort_values("median_hvg_umi")
    points_file = OUTPUT / "01B_four_class_mi_points.csv"
    points.to_csv(points_file, index=False)
    subprocess.run(
        ["Rscript", str(FIT_SCRIPT), str(points_file), str(OUTPUT)],
        check=True,
    )
    curve = pd.read_csv(OUTPUT / "01B_four_class_mi_curve.csv").sort_values("U")
    if not np.all(np.diff(curve["I_fitted"]) >= -1e-12):
        raise RuntimeError("Fitted four-class cell-type MI curve is not monotone")
    full_depth = points.loc[points["sampling_rate_of_query_pool"].idxmax()]
    full_umi = float(full_depth["median_hvg_umi"])
    full_information = float(np.interp(full_umi, curve["U"], curve["I_fitted"]))

    # The four final-figure depths are anchored to the corrected global RNA
    # information curve, not to this panel's cell-type MI curve.  Sampling
    # rates are obtained from the empirical global UMI-depth calibration.
    global_curve = pd.read_csv(
        GLOBAL_MI_OUTPUT / "07_umi_anchored_curve.csv"
    ).sort_values("U")
    global_points = pd.read_csv(
        GLOBAL_MI_OUTPUT / "07_empirical_umi_points.csv"
    )
    global_rate_calibration = (
        global_points.groupby("sampling_rate_of_query_pool", as_index=False)["U"]
        .median()
        .sort_values("U")
    )
    global_i_zero = float(np.interp(0.0, global_curve["U"], global_curve["I_fitted"]))
    global_i_n = float(np.interp(full_umi, global_curve["U"], global_curve["I_fitted"]))
    global_information_span = global_i_n - global_i_zero
    if global_information_span <= 0:
        raise RuntimeError("Global recoverable information span is not positive")

    target_rows = []
    for index, information_fraction in enumerate(INFORMATION_FRACTIONS):
        target_global_information = global_i_zero + information_fraction * global_information_span
        target_umi = float(np.interp(
            target_global_information, global_curve["I_fitted"], global_curve["U"]
        ))
        target_rate = float(np.interp(
            target_umi,
            global_rate_calibration["U"],
            global_rate_calibration["sampling_rate_of_query_pool"],
        ))
        if np.isclose(information_fraction, 1.0):
            target_umi, target_rate = full_umi, 1.0
        target_rows.append({
            "level_index": index + 1,
            "target_information_fraction_of_full_depth": information_fraction,
            "target_global_rna_information": target_global_information,
            "target_cell_type_mi": float(np.interp(target_umi, curve["U"], curve["I_fitted"])),
            "target_median_hvg_umi": target_umi,
            "sampling_rate_of_query_pool": target_rate,
            "seed": SEED + 10_000 * index + 1,
        })
    targets = pd.DataFrame(target_rows)

    embeddings = []
    coordinate_frames = []
    realized_rows = []
    for row in targets.itertuples(index=False):
        query = thin_counts(query_pool, row.sampling_rate_of_query_pool, row.seed)
        totals = np.asarray(query.sum(axis=1)).ravel()
        realized_umi = float(np.median(totals))
        values = log_normalize_dense(query)
        pca = PCA(n_components=PCA_COMPONENTS, svd_solver="randomized", random_state=row.seed)
        scores = pca.fit_transform(values)
        q_rna = orthonormal_scores(scores, PCA_RANK)
        raw_information = subspace_information(q_rna, q_label)
        null_rng = np.random.default_rng(row.seed + 700_000)
        null_mean = float(np.mean([
            subspace_information(q_rna, q_label[null_rng.permutation(len(q_label))])
            for _ in range(N_NULL_PERMUTATIONS)
        ]))
        empirical_information = max(0.0, raw_information - null_mean)
        fitted_information = float(np.interp(realized_umi, curve["U"], curve["I_fitted"]))
        fitted_global_information = float(np.interp(
            realized_umi, global_curve["U"], global_curve["I_fitted"]
        ))

        adata = ad.AnnData(X=scores[:, :PCA_COMPONENTS].astype(np.float32))
        sc.pp.neighbors(adata, n_neighbors=30, use_rep="X", metric="cosine", random_state=row.seed)
        sc.tl.umap(adata, min_dist=0.30, spread=1.0, random_state=row.seed)
        embedding = np.asarray(adata.obsm["X_umap"], dtype=np.float64)
        embeddings.append(embedding)
        coordinate_frames.append(pd.DataFrame({
            "cell_id": cells,
            "Cell_type": display_labels.to_numpy(),
            "MI_cell_type": mi_labels.to_numpy(),
            "Time_point": time_points.to_numpy(),
            "Cell_type_time": display_labels.str.cat(time_points, sep=" · ").to_numpy(),
            "level_index": row.level_index,
            "target_information_fraction_of_full_depth": row.target_information_fraction_of_full_depth,
            "sampling_rate_of_query_pool": row.sampling_rate_of_query_pool,
            "median_hvg_umi": realized_umi,
            "umap_1_raw": embedding[:, 0],
            "umap_2_raw": embedding[:, 1],
        }))
        realized_rows.append({
            **row._asdict(),
            "median_hvg_umi_realized": realized_umi,
            "mean_hvg_umi_realized": float(np.mean(totals)),
            "zero_hvg_umi_cells": int(np.count_nonzero(totals == 0)),
            "cell_type_mi_empirical": empirical_information,
            "cell_type_mi_fitted_at_realized_umi": fitted_information,
            "fitted_information_fraction_realized": fitted_information / full_information,
            "global_rna_information_fitted_at_realized_umi": fitted_global_information,
            "global_recoverable_information_fraction_realized": (
                (fitted_global_information - global_i_zero) / global_information_span
            ),
        })
        print(
            f"fraction={row.target_information_fraction_of_full_depth:.2f} "
            f"rate={row.sampling_rate_of_query_pool:.6f} U={realized_umi:g} "
            f"I_emp={empirical_information:.4f} I_fit={fitted_information:.4f}",
            flush=True,
        )

    aligned = [align_embedding(embedding, embeddings[-1]) for embedding in embeddings]
    limits = common_limits(aligned)
    for frame, embedding in zip(coordinate_frames, aligned):
        frame["umap_1_aligned"] = embedding[:, 0]
        frame["umap_2_aligned"] = embedding[:, 1]
    pd.concat(coordinate_frames, ignore_index=True).to_csv(
        OUTPUT / "01B_umap_coordinates.csv.gz", index=False
    )

    realized = pd.DataFrame(realized_rows)
    realized.to_csv(OUTPUT / "01B_information_selected_depths.csv", index=False)
    save_umaps_from_coordinates()
    save_legend()

    config = {
        "panel": "B",
        "task": "cell-type clustering UMAP",
        "information_reference": (
            "corrected global RNA recoverable information: "
            "[I(U)-I(0)]/[I_N-I(0)]"
        ),
        "global_i_zero": global_i_zero,
        "global_i_n": global_i_n,
        "target_median_hvg_umi": targets["target_median_hvg_umi"].tolist(),
        "target_sampling_rates_of_query_pool": targets["sampling_rate_of_query_pool"].tolist(),
        "full_depth_median_hvg_umi": full_umi,
        "full_depth_fitted_cell_type_mi": full_information,
        "information_fractions": list(INFORMATION_FRACTIONS),
        "point_color": "explicit adjacent hex colors for five displayed cell types crossed with time point",
        "point_shape": "circle for all cells",
        "time_order": list(TIME_ORDER),
        "cell_type_time_colors": CELL_TYPE_TIME_COLORS,
        "mi_cell_type_collapse": {
            "TN*": "TN", "TCM*": "TCM", "TEM*_except_TEMRA": "TEM",
            "TEMRA*": "Other", "nTreg*": "Other", "otherwise": "Other",
        },
        "display_cell_type_collapse": {
            "TN*": "TN", "TCM*": "TCM", "TEM*_except_TEMRA": "TEM",
            "TEMRA*": "TEMRA", "nTreg*": "nTreg", "otherwise": "excluded Other",
        },
        "n_display_cells": int(np.count_nonzero(display_label_values != "Other")),
        "mi_scan_rates": list(RATES),
        "curve_inversion": "linear interpolation on the corrected global RNA UMI-anchored curve",
        "rate_mapping": (
            "linear interpolation of global empirical median UMI versus "
            "query-pool sampling rate"
        ),
        "disjoint_molecular_views": True,
        "reference_probability": REFERENCE_PROBABILITY,
        "n_cells": int(len(cells)),
        "n_hvgs": int(counts.shape[1]),
        "rna_mi_rank": PCA_RANK,
        "label_matrix_rank": int(q_label.shape[1]),
        "n_null_permutations": N_NULL_PERMUTATIONS,
        "umap": {"neighbors": 30, "metric": "cosine", "min_dist": 0.30, "spread": 1.0},
        "display_alignment": "orthogonal Procrustes rotation/reflection plus global scale to full-depth view",
        "seed": SEED,
    }
    (OUTPUT / "01B_config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
