#!/usr/bin/env python3
"""13: Comparable frozen 1D projections for four candidate T-cell pairs."""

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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from pipeline_config import OUTPUTS


INPUT = OUTPUTS / "05_scscale_hvg_matrix"
METADATA = OUTPUTS / "03_testing_matrix" / "03_metadata.csv.gz"
OUTPUT = OUTPUTS / "13_candidate_1d_separations"
RATES = (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30,
         0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
OVERVIEW_RATES = (0.05, 0.10, 0.25, 0.50, 1.00)
PAIRS = (("TCM", "TEMRA"), ("TCM", "TEM"), ("TN", "TCM"), ("TEM", "TEMRA"))
REFERENCE_PROBABILITY = 0.5
PCA_RANK = 20
SEED = 20260819
LEFT_COLOR = "#E87521"
RIGHT_COLOR = "#7656A5"
INK = "#111827"
MUTED = "#64748B"


def pair_key(pair: tuple[str, str]) -> str:
    return f"{pair[0].lower()}_{pair[1].lower()}"


def pair_label(pair: tuple[str, str]) -> str:
    return f"{pair[0]}–{pair[1]}"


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


def standardized(values: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    result = (values - mean) / scale
    return np.clip(result, -10.0, 10.0, out=result)


def fit_donor_models(reference_values: np.ndarray, labels: np.ndarray,
                     donors: np.ndarray, positive: str) -> dict[str, tuple]:
    models: dict[str, tuple] = {}
    for held_out in sorted(np.unique(donors)):
        train = donors != held_out
        test = ~train
        if np.unique(labels[train]).size != 2 or np.unique(labels[test]).size != 2:
            raise ValueError(f"Both classes are required for held-out donor {held_out}")
        mean = reference_values[train].mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = reference_values[train].std(axis=0, dtype=np.float64).astype(np.float32)
        scale[~np.isfinite(scale) | (scale <= 0)] = 1.0
        train_scaled = standardized(reference_values[train], mean, scale)
        pca = PCA(n_components=PCA_RANK, svd_solver="randomized", random_state=SEED)
        train_scores = pca.fit_transform(train_scaled)
        classifier = LogisticRegression(
            class_weight="balanced", solver="liblinear", random_state=SEED,
            max_iter=2_000,
        )
        classifier.fit(train_scores, (labels[train] == positive).astype(int))
        margin_scale = float(np.std(classifier.decision_function(train_scores), ddof=1))
        if not np.isfinite(margin_scale) or margin_scale <= 0:
            raise ValueError(f"Invalid margin scale for held-out donor {held_out}")
        models[str(held_out)] = (test, mean, scale, pca, classifier, margin_scale)
    return models


def project_out_of_donor(values: np.ndarray, models: dict[str, tuple]) -> np.ndarray:
    result = np.full(values.shape[0], np.nan, dtype=np.float64)
    for test, mean, scale, pca, classifier, margin_scale in models.values():
        transformed = standardized(values[test], mean, scale)
        result[test] = classifier.decision_function(pca.transform(transformed)) / margin_scale
    if not np.isfinite(result).all():
        raise RuntimeError("Some held-out cells did not receive a projection")
    return result


def density_curves(scores: np.ndarray, labels: np.ndarray,
                   pair: tuple[str, str], x_grid: np.ndarray) -> dict[str, np.ndarray]:
    return {name: gaussian_kde(scores[labels == name])(x_grid) for name in pair}


def style_density_axis(axis: plt.Axes) -> None:
    axis.axvline(0, color="#94A3B8", linewidth=0.8, linestyle=":")
    axis.set_yticks([])
    axis.tick_params(axis="x", labelsize=7.5, colors=MUTED)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#CBD5E1")


def plot_pair_grid(pair: tuple[str, str], projections: dict[float, np.ndarray],
                   labels: np.ndarray, metrics: pd.DataFrame) -> None:
    all_scores = np.concatenate(list(projections.values()))
    x_low, x_high = np.quantile(all_scores, [0.002, 0.998])
    pad = 0.06 * max(x_high - x_low, 1e-6)
    x_grid = np.linspace(x_low - pad, x_high + pad, 500)
    figure, axes = plt.subplots(2, 7, figsize=(20.5, 6.7), sharex=True)
    indexed = metrics.set_index("sampling_rate_of_query_pool")
    for axis, rate in zip(axes.flat, RATES):
        scores = projections[rate]
        curves = density_curves(scores, labels, pair, x_grid)
        for name, color in zip(pair, (LEFT_COLOR, RIGHT_COLOR)):
            axis.fill_between(x_grid, curves[name], color=color, alpha=0.10)
            axis.plot(x_grid, curves[name], color=color, linewidth=1.9)
        row = indexed.loc[rate]
        axis.set_title(f"{row.median_hvg_umi:g} UMI/cell", fontsize=9.5,
                       fontweight="bold", color=INK, loc="left")
        axis.text(0.97, 0.91, f"AUC {row.roc_auc:.2f}", transform=axis.transAxes,
                  ha="right", va="top", fontsize=7.8, color=MUTED)
        axis.set_xlim(x_grid[0], x_grid[-1])
        style_density_axis(axis)
    handles = [
        Line2D([0], [0], color=color, linewidth=2.4, label=name)
        for name, color in zip(pair, (LEFT_COLOR, RIGHT_COLOR))
    ]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
                  ncol=2, frameon=False, fontsize=9)
    figure.suptitle(f"{pair_label(pair)} one-dimensional separation across RNA depth",
                    x=0.025, y=0.985, ha="left", va="top", fontsize=18,
                    fontweight="bold", color=INK)
    figure.text(0.025, 0.925,
                "Leave-one-donor-out logistic projections learned from disjoint reference molecules and frozen across query depths",
                ha="left", va="top", fontsize=9.3, color=MUTED)
    figure.text(0.5, 0.055,
                f"Standardized classifier margin  ({pair[0]}  ←  decision boundary  →  {pair[1]})",
                ha="center", fontsize=10, color=INK)
    figure.tight_layout(rect=(0.02, 0.11, 0.995, 0.87), h_pad=1.2, w_pad=0.55)
    stem = f"13_{pair_key(pair)}_projection_grid"
    figure.savefig(OUTPUT / f"{stem}.png", dpi=300, facecolor="white")
    figure.savefig(OUTPUT / f"{stem}.pdf", facecolor="white")
    plt.close(figure)


def plot_overview(all_projections: dict[str, dict[float, np.ndarray]],
                  pair_data: dict[str, tuple[np.ndarray, pd.DataFrame]]) -> None:
    figure, axes = plt.subplots(len(PAIRS), len(OVERVIEW_RATES), figsize=(15.2, 10.5))
    for row_index, pair in enumerate(PAIRS):
        key = pair_key(pair)
        labels, metrics = pair_data[key]
        projections = all_projections[key]
        selected = np.concatenate([projections[rate] for rate in OVERVIEW_RATES])
        x_low, x_high = np.quantile(selected, [0.002, 0.998])
        pad = 0.06 * max(x_high - x_low, 1e-6)
        x_grid = np.linspace(x_low - pad, x_high + pad, 400)
        indexed = metrics.set_index("sampling_rate_of_query_pool")
        for column_index, rate in enumerate(OVERVIEW_RATES):
            axis = axes[row_index, column_index]
            scores = projections[rate]
            curves = density_curves(scores, labels, pair, x_grid)
            for name, color in zip(pair, (LEFT_COLOR, RIGHT_COLOR)):
                axis.fill_between(x_grid, curves[name], color=color, alpha=0.10)
                axis.plot(x_grid, curves[name], color=color, linewidth=1.7)
            row = indexed.loc[rate]
            axis.text(0.97, 0.91, f"AUC {row.roc_auc:.2f}", transform=axis.transAxes,
                      ha="right", va="top", fontsize=7.7, color=MUTED)
            if row_index == 0:
                axis.set_title(f"{rate:g}× query pool", fontsize=10,
                               fontweight="bold", color=INK)
            if column_index == 0:
                axis.set_ylabel(pair_label(pair), fontsize=10.5,
                                fontweight="bold", color=INK)
            axis.text(0.03, 0.91, f"{row.median_hvg_umi:g} UMI", transform=axis.transAxes,
                      ha="left", va="top", fontsize=7.7, color=MUTED)
            axis.set_xlim(x_grid[0], x_grid[-1])
            style_density_axis(axis)
    figure.suptitle("Candidate one-dimensional T-cell separations",
                    x=0.055, y=0.99, ha="left", va="top", fontsize=18,
                    fontweight="bold", color=INK)
    figure.text(0.055, 0.953,
                "Rows are candidate classification boundaries; columns sample the shared UMI-thinning series",
                ha="left", va="top", fontsize=9.4, color=MUTED)
    handles = [
        Line2D([0], [0], color=LEFT_COLOR, linewidth=2.4, label="left-hand class"),
        Line2D([0], [0], color=RIGHT_COLOR, linewidth=2.4, label="right-hand class"),
    ]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.008),
                  ncol=2, frameon=False, fontsize=9)
    figure.text(0.5, 0.045, "Standardized donor-held-out classifier margin",
                ha="center", fontsize=10, color=INK)
    figure.tight_layout(rect=(0.04, 0.075, 0.995, 0.92), h_pad=0.9, w_pad=0.55)
    figure.savefig(OUTPUT / "13_candidate_pair_overview.png", dpi=300, facecolor="white")
    figure.savefig(OUTPUT / "13_candidate_pair_overview.pdf", facecolor="white")
    plt.close(figure)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(INPUT / "05_counts_2000_hvg_genes_by_cells.mtx.gz", "rb") as handle:
        counts = mmread(handle).tocsr().T.astype(np.int32)
    cells = pd.read_csv(INPUT / "05_cells.csv.gz", dtype=str)["cell_id"].to_numpy()
    metadata = pd.read_csv(METADATA, dtype=str).set_index("cell_id").reindex(cells)
    if counts.shape != (5_868, 2_000) or len(cells) != counts.shape[0]:
        raise ValueError("Unexpected count-matrix or cell-index shape")
    broad = metadata["Cell_population"].map(collapsed_cell_type).to_numpy()
    donors_all = metadata["Donor"].to_numpy()

    split_rng = np.random.default_rng(SEED)
    reference = counts.copy()
    reference.data = split_rng.binomial(reference.data, REFERENCE_PROBABILITY).astype(np.int32)
    reference.eliminate_zeros()
    query_pool = (counts - reference).tocsr()
    query_pool.eliminate_zeros()
    if (reference + query_pool != counts).nnz:
        raise ValueError("Disjoint molecular views do not reconstruct full counts")
    reference_values = log_normalize_dense(reference)

    masks, labels_by_pair, donors_by_pair, models_by_pair = {}, {}, {}, {}
    for pair in PAIRS:
        key = pair_key(pair)
        use = np.isin(broad, pair)
        labels = broad[use]
        donors = donors_all[use]
        donor_table = pd.crosstab(donors, labels)
        if donor_table.shape != (3, 2) or (donor_table == 0).any().any():
            raise ValueError(f"Every donor must contain both classes for {pair}")
        masks[key] = use
        labels_by_pair[key] = labels
        donors_by_pair[key] = donors
        models_by_pair[key] = fit_donor_models(
            reference_values[use], labels, donors, positive=pair[1]
        )

    all_projections: dict[str, dict[float, np.ndarray]] = {
        pair_key(pair): {} for pair in PAIRS
    }
    metric_rows, score_rows = [], []
    for rate_index, rate in enumerate(RATES):
        seed = SEED + 10_000 * rate_index + 1
        query = thin_counts(query_pool, rate, seed)
        values = log_normalize_dense(query)
        totals_all = np.asarray(query.sum(axis=1)).ravel()
        for pair in PAIRS:
            key = pair_key(pair)
            use = masks[key]
            labels = labels_by_pair[key]
            donors = donors_by_pair[key]
            projection = project_out_of_donor(values[use], models_by_pair[key])
            all_projections[key][rate] = projection
            binary = (labels == pair[1]).astype(int)
            median_umi = float(np.median(totals_all[use]))
            auc = float(roc_auc_score(binary, projection))
            metric_rows.append({
                "pair": pair_label(pair), "left_class": pair[0],
                "right_class": pair[1], "sampling_rate_of_query_pool": rate,
                "median_hvg_umi": median_umi, "roc_auc": auc,
                "n_cells": int(np.count_nonzero(use)),
                "n_left": int(np.count_nonzero(labels == pair[0])),
                "n_right": int(np.count_nonzero(labels == pair[1])),
            })
            score_rows.append(pd.DataFrame({
                "pair": pair_label(pair), "cell_id": cells[use], "Donor": donors,
                "Cell_type": labels, "sampling_rate_of_query_pool": rate,
                "median_hvg_umi": median_umi,
                "standardized_classifier_margin": projection,
            }))
            print(f"pair={pair_label(pair)} rate={rate:.3f} U={median_umi:g} AUC={auc:.4f}",
                  flush=True)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUTPUT / "13_candidate_pair_metrics.csv", index=False)
    pd.concat(score_rows, ignore_index=True).to_csv(
        OUTPUT / "13_candidate_pair_projection_scores.csv.gz", index=False,
        compression="gzip",
    )
    pair_data = {}
    for pair in PAIRS:
        key = pair_key(pair)
        pair_metrics = metrics.loc[metrics["pair"] == pair_label(pair)].copy()
        pair_data[key] = (labels_by_pair[key], pair_metrics)
        plot_pair_grid(pair, all_projections[key], labels_by_pair[key], pair_metrics)
    plot_overview(all_projections, pair_data)
    config = {
        "pairs": [list(pair) for pair in PAIRS], "rates": list(RATES),
        "overview_rates": list(OVERVIEW_RATES),
        "classifier": "leave-one-donor-out balanced logistic regression",
        "classifier_pca_rank": PCA_RANK,
        "training_view": "disjoint reference molecules",
        "evaluation_view": "thinned disjoint query molecules",
        "margin_standardization": "training-reference decision score SD",
        "seed": SEED,
    }
    (OUTPUT / "13_config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
