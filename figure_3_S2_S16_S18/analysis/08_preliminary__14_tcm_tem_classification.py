#!/usr/bin/env python3
"""14: Dedicated TCM-versus-TEM projections, empirical label MI, and metrics."""

from __future__ import annotations

import gzip
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from statsmodels.nonparametric.smoothers_lowess import lowess

from pipeline_config import OUTPUTS


INPUT = OUTPUTS / "05_scscale_hvg_matrix"
METADATA = OUTPUTS / "03_testing_matrix" / "03_metadata.csv.gz"
PROJECTION_INPUT = OUTPUTS / "13_candidate_1d_separations"
OUTPUT = OUTPUTS / "14_tcm_tem_classification"
RATES = (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30,
         0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
REFERENCE_PROBABILITY = 0.5
CLASSES = ("TCM", "TEM")
PAIR_LABEL = "TCM–TEM"
COLORS = {"TCM": "#E87521", "TEM": "#7656A5"}
MI_PCA_RANK = 8
N_NULL_PERMUTATIONS = 50
LOWESS_FRACTION = 0.55
SEED = 20260819
INK = "#111827"
MUTED = "#64748B"
GRID = "#E5E7EB"
METRIC_STYLES = {
    "roc_auc": ("Donor-held-out ROC AUC", "#2453D4", "o", "-", 0.5),
    "average_precision": ("Average precision", "#E87521", "s", "--", None),
    "balanced_accuracy": ("Balanced accuracy", "#667A2F", "^", "-.", 0.5),
    "score_separation": ("Standardized score separation", "#7656A5", "D", ":", 0.0),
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


def label_basis(labels: np.ndarray) -> np.ndarray:
    binary = (labels == "TEM").astype(np.float64)
    binary -= binary.mean()
    norm = np.linalg.norm(binary)
    if norm <= 0:
        raise ValueError("Binary label vector has zero norm")
    return (binary / norm)[:, None]


def value_basis(values: np.ndarray, rank: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    values -= values.mean(axis=0, keepdims=True)
    u, singular, _ = np.linalg.svd(values, full_matrices=False)
    tolerance = max(values.shape) * np.finfo(float).eps * singular[0]
    effective_rank = min(rank, int(np.count_nonzero(singular > tolerance)))
    if effective_rank < 1:
        raise ValueError("RNA representation has zero effective rank")
    return u[:, :effective_rank]


def subspace_information(q_x: np.ndarray, q_y: np.ndarray) -> tuple[float, np.ndarray]:
    correlations = np.linalg.svd(q_x.T @ q_y, compute_uv=False)
    gamma = np.clip(correlations ** 2, 0.0, 1.0 - 1e-12)
    return float(-0.5 * np.log1p(-gamma).sum()), correlations


def score_separation(labels: np.ndarray, scores: np.ndarray) -> float:
    left = scores[labels == "TCM"]
    right = scores[labels == "TEM"]
    pooled = np.sqrt(0.5 * (np.var(left, ddof=1) + np.var(right, ddof=1)))
    return float((np.mean(right) - np.mean(left)) / max(pooled, 1e-12))


def plot_projection_grid(projections: dict[float, np.ndarray], labels: np.ndarray,
                         points: pd.DataFrame) -> None:
    all_scores = np.concatenate(list(projections.values()))
    x_low, x_high = np.quantile(all_scores, [0.002, 0.998])
    pad = 0.06 * max(x_high - x_low, 1e-6)
    x_grid = np.linspace(x_low - pad, x_high + pad, 500)
    figure, axes = plt.subplots(4, 4, figsize=(14.8, 12.2), sharex=True)
    indexed = points.set_index("sampling_rate_of_query_pool")
    for index, axis in enumerate(axes.flat):
        if index >= len(RATES):
            axis.axis("off")
            continue
        rate = RATES[index]
        projection = projections[rate]
        for name in CLASSES:
            density = gaussian_kde(projection[labels == name])(x_grid)
            axis.fill_between(x_grid, density, color=COLORS[name], alpha=0.10)
            axis.plot(x_grid, density, color=COLORS[name], linewidth=1.9)
        row = indexed.loc[rate]
        axis.set_title(f"{row.median_hvg_umi:g} UMI/cell", fontsize=10.5,
                       fontweight="bold", color=INK, loc="left")
        axis.text(0.98, 0.92, f"MI {row.I_empirical:.3f}  ·  AUC {row.roc_auc:.2f}",
                  transform=axis.transAxes, ha="right", va="top", fontsize=8,
                  color=MUTED)
        axis.axvline(0, color="#94A3B8", linewidth=0.8, linestyle=":")
        axis.set_xlim(x_grid[0], x_grid[-1])
        axis.set_yticks([])
        axis.tick_params(axis="x", labelsize=8, colors=MUTED)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#CBD5E1")
    handles = [Line2D([0], [0], color=COLORS[name], linewidth=2.4, label=name)
               for name in CLASSES]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015),
                  ncol=2, frameon=False, fontsize=9)
    figure.suptitle("TCM–TEM one-dimensional classification across RNA depth",
                    x=0.035, y=0.985, ha="left", va="top", fontsize=18,
                    fontweight="bold", color=INK)
    figure.text(0.035, 0.95,
                "Leave-one-donor-out logistic classifiers learned from disjoint reference molecules and frozen across query depths",
                ha="left", va="top", fontsize=9.5, color=MUTED)
    figure.text(0.5, 0.055,
                "Standardized classifier margin  (TCM  ←  decision boundary  →  TEM)",
                ha="center", fontsize=10.5, color=INK)
    figure.tight_layout(rect=(0.025, 0.10, 0.99, 0.92), h_pad=1.0, w_pad=0.7)
    figure.savefig(OUTPUT / "14_tcm_tem_projection_grid.png", dpi=300, facecolor="white")
    figure.savefig(OUTPUT / "14_tcm_tem_projection_grid.pdf", facecolor="white")
    plt.close(figure)


def plot_metric_trends(points: pd.DataFrame) -> pd.DataFrame:
    smooth_rows = []
    prevalence = float(points["positive_prevalence"].iloc[0])
    figure, axes = plt.subplots(2, 2, figsize=(10.4, 7.8), sharex=True)
    for axis, (metric, style) in zip(axes.flat, METRIC_STYLES.items()):
        label, color, marker, linestyle, baseline = style
        fitted = lowess(points[metric], points["median_hvg_umi"],
                        frac=LOWESS_FRACTION, it=0, return_sorted=True)
        axis.plot(fitted[:, 0], fitted[:, 1], color=color, linewidth=2.3,
                  linestyle=linestyle, zorder=2)
        axis.scatter(points["median_hvg_umi"], points[metric], s=46,
                     marker=marker, color=color, edgecolor="white",
                     linewidth=0.7, zorder=3)
        if metric == "average_precision":
            baseline = prevalence
        if baseline is not None:
            axis.axhline(baseline, color="#94A3B8", linewidth=0.9, linestyle=":")
        axis.set_ylabel(label, fontsize=10.5, color=INK)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.tick_params(axis="both", labelsize=9, colors=INK)
        axis.spines[["top", "right"]].set_visible(False)
        smooth_rows.extend({"metric": metric, "median_hvg_umi": float(x),
                            "value": float(y)} for x, y in fitted)
    for axis in axes[-1, :]:
        axis.set_xlabel("Median query UMI per selected cell within 2,000 HVGs", fontsize=10.5)
        axis.set_xlim(0, max(points["median_hvg_umi"]) * 1.04)
    figure.suptitle("TCM–TEM classification metrics across RNA depth",
                    x=0.075, y=0.975, ha="left", va="top", fontsize=17,
                    fontweight="bold", color=INK)
    figure.text(0.075, 0.925,
                "Dots are observed leave-one-donor-out values; lines are LOWESS trends. Dotted rules show chance baselines.",
                ha="left", va="top", fontsize=9.3, color=MUTED)
    figure.tight_layout(rect=(0.03, 0.03, 0.99, 0.88), h_pad=1.0, w_pad=1.0)
    figure.savefig(OUTPUT / "14_tcm_tem_metrics_over_umi.png", dpi=300, facecolor="white")
    figure.savefig(OUTPUT / "14_tcm_tem_metrics_over_umi.pdf", facecolor="white")
    plt.close(figure)
    return pd.DataFrame(smooth_rows)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(INPUT / "05_counts_2000_hvg_genes_by_cells.mtx.gz", "rb") as handle:
        counts = mmread(handle).tocsr().T.astype(np.int32)
    cells = pd.read_csv(INPUT / "05_cells.csv.gz", dtype=str)["cell_id"].to_numpy()
    metadata = pd.read_csv(METADATA, dtype=str).set_index("cell_id").reindex(cells)
    broad = metadata["Cell_population"].map(collapsed_cell_type).to_numpy()
    use = np.isin(broad, CLASSES)
    labels = broad[use]
    selected_cells = cells[use]
    if len(labels) != 2_465 or np.count_nonzero(labels == "TCM") != 1_443 \
            or np.count_nonzero(labels == "TEM") != 1_022:
        raise ValueError("Unexpected TCM/TEM cell counts")

    saved_scores = pd.read_csv(
        PROJECTION_INPUT / "13_candidate_pair_projection_scores.csv.gz", dtype={"cell_id": str}
    )
    saved_scores = saved_scores.loc[saved_scores["pair"] == PAIR_LABEL].copy()
    if len(saved_scores) != len(labels) * len(RATES):
        raise ValueError("Unexpected number of saved TCM/TEM projections")
    saved_metrics = pd.read_csv(PROJECTION_INPUT / "13_candidate_pair_metrics.csv")
    saved_metrics = saved_metrics.loc[saved_metrics["pair"] == PAIR_LABEL].copy()

    split_rng = np.random.default_rng(SEED)
    reference = counts.copy()
    reference.data = split_rng.binomial(reference.data, REFERENCE_PROBABILITY).astype(np.int32)
    reference.eliminate_zeros()
    query_pool = (counts - reference).tocsr()
    query_pool.eliminate_zeros()
    if (reference + query_pool != counts).nnz:
        raise ValueError("Disjoint molecular views do not reconstruct full counts")
    q_label = label_basis(labels)

    point_rows, canonical_rows, score_rows = [], [], []
    projections: dict[float, np.ndarray] = {}
    for rate_index, rate in enumerate(RATES):
        seed = SEED + 10_000 * rate_index + 1
        query = thin_counts(query_pool, rate, seed)[use]
        totals = np.asarray(query.sum(axis=1)).ravel()
        median_umi = float(np.median(totals))
        values = log_normalize_dense(query)
        pca_scores = PCA(n_components=MI_PCA_RANK, svd_solver="randomized",
                         random_state=seed).fit_transform(values)
        q_rna = value_basis(pca_scores, MI_PCA_RANK)
        raw_information, correlations = subspace_information(q_rna, q_label)
        null_rng = np.random.default_rng(seed + 700_000)
        null = [subspace_information(q_rna, q_label[null_rng.permutation(len(q_label))])[0]
                for _ in range(N_NULL_PERMUTATIONS)]
        null_mean = float(np.mean(null))
        empirical_information = max(0.0, raw_information - null_mean)

        selected = saved_scores.loc[
            np.isclose(saved_scores["sampling_rate_of_query_pool"], rate)
        ].set_index("cell_id").reindex(selected_cells)
        if selected["standardized_classifier_margin"].isna().any():
            raise ValueError(f"Missing saved projection at rate {rate}")
        if not np.array_equal(selected["Cell_type"].to_numpy(), labels):
            raise ValueError(f"Saved label mismatch at rate {rate}")
        projection = selected["standardized_classifier_margin"].to_numpy()
        projections[rate] = projection
        binary = (labels == "TEM").astype(int)
        auc = float(roc_auc_score(binary, projection))
        expected = saved_metrics.loc[
            np.isclose(saved_metrics["sampling_rate_of_query_pool"], rate)
        ].iloc[0]
        if abs(auc - float(expected["roc_auc"])) > 1e-12 or median_umi != float(expected["median_hvg_umi"]):
            raise ValueError(f"Projection or depth mismatch at rate {rate}")
        row = {
            "sampling_rate_of_query_pool": rate, "median_hvg_umi": median_umi,
            "mean_hvg_umi": float(np.mean(totals)),
            "zero_hvg_umi_cells": int(np.count_nonzero(totals == 0)),
            "I_raw": raw_information, "I_null_mean": null_mean,
            "I_empirical": empirical_information, "rna_rank": MI_PCA_RANK,
            "label_matrix_rank": 1, "roc_auc": auc,
            "average_precision": float(average_precision_score(binary, projection)),
            "balanced_accuracy": float(balanced_accuracy_score(binary, projection >= 0)),
            "score_separation": score_separation(labels, projection),
            "n_cells": int(len(labels)), "n_tcm": int(np.count_nonzero(labels == "TCM")),
            "n_tem": int(np.count_nonzero(labels == "TEM")),
            "n_donors": int(metadata.loc[use, "Donor"].nunique()),
            "positive_prevalence": float(np.mean(binary)),
        }
        point_rows.append(row)
        canonical_rows.extend({
            "sampling_rate_of_query_pool": rate, "median_hvg_umi": median_umi,
            "component": component, "canonical_correlation": float(correlation),
        } for component, correlation in enumerate(correlations, 1))
        score_rows.append(pd.DataFrame({
            "cell_id": selected_cells, "Donor": metadata.loc[use, "Donor"].to_numpy(),
            "Cell_type": labels, "sampling_rate_of_query_pool": rate,
            "median_hvg_umi": median_umi,
            "standardized_classifier_margin": projection,
        }))
        print(f"rate={rate:.3f} U={median_umi:g} MI={empirical_information:.4f} "
              f"AUC={row['roc_auc']:.4f} AP={row['average_precision']:.4f} "
              f"BA={row['balanced_accuracy']:.4f} d={row['score_separation']:.4f}",
              flush=True)

    points = pd.DataFrame(point_rows)
    points.to_csv(OUTPUT / "14_tcm_tem_points.csv", index=False)
    pd.DataFrame(canonical_rows).to_csv(OUTPUT / "14_tcm_tem_canonical_correlations.csv", index=False)
    pd.concat(score_rows, ignore_index=True).to_csv(
        OUTPUT / "14_tcm_tem_projection_scores.csv.gz", index=False, compression="gzip")
    correlations = [{
        "metric": metric,
        "pearson_with_empirical_label_mi": float(points[metric].corr(points["I_empirical"])),
        "spearman_with_empirical_label_mi": float(points[metric].corr(points["I_empirical"], method="spearman")),
    } for metric in METRIC_STYLES]
    pd.DataFrame(correlations).to_csv(OUTPUT / "14_metric_correlations_with_label_mi.csv", index=False)
    plot_projection_grid(projections, labels, points)
    plot_metric_trends(points).to_csv(OUTPUT / "14_tcm_tem_metrics_lowess.csv", index=False)
    config = {
        "classes": list(CLASSES), "rates": list(RATES),
        "projection_source": "step 13 validated leave-one-donor-out frozen classifiers",
        "reference_probability": REFERENCE_PROBABILITY,
        "classifier_pca_rank": 20, "mi_rna_rank": MI_PCA_RANK,
        "mi_label_rank": 1, "n_null_permutations": N_NULL_PERMUTATIONS,
        "n_selected_cells": int(len(labels)), "n_tcm": 1443, "n_tem": 1022,
        "seed": SEED,
    }
    (OUTPUT / "14_config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
