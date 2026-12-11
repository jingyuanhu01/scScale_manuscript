#!/usr/bin/env python3
"""Panel C: all-cell donor-held-out 1D T-cell separations at 16h."""

from __future__ import annotations

import json
import shutil
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold


ROOT = Path("/n/holylabs/rongma_lab/Lab/scaling_law")
WORK = ROOT / "jingyuan/figure3_final_audit/02_mi_level_task_grid"
PANEL_B = WORK / "results" / "01_clustering"
OUTPUT = WORK / "results" / "02_1d_projection"
INTERMEDIATE = WORK / "intermediate" / "02_panel_c_all_cells_16h"

COUNT_MATRIX = INTERMEDIATE / "02A_counts_2000_hvg.npz"
METADATA = INTERMEDIATE / "02A_metadata.csv.gz"
SELECTED_DEPTHS = PANEL_B / "01B_information_selected_depths.csv"

TIME_POINT = "16h"
CELL_TYPES = ("TN", "TCM", "TEM", "TEMRA")
PAIRS = tuple(combinations(CELL_TYPES, 2))
COLORS = {
    "TN": "#6BAED6",
    "TCM": "#74C476",
    "TEM": "#FD8D3C",
    "TEMRA": "#9E9AC8",
}
REFERENCE_PROBABILITY = 0.5
PCA_RANK = 20
N_DONOR_FOLDS = 5
MAX_KDE_CELLS_PER_CLASS = 20_000
SEED = 20260819
INK = "#111827"
MUTED = "#64748B"


def collapsed_cell_type(value: str) -> str:
    if value.startswith("TEMRA"):
        return "TEMRA"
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


def standardized(values: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    result = (values - mean) / scale
    return np.clip(result, -10.0, 10.0, out=result)


def fit_donor_models(
    reference_values: np.ndarray,
    labels: np.ndarray,
    donors: np.ndarray,
    positive: str,
) -> dict[str, tuple]:
    models: dict[str, tuple] = {}
    splitter = GroupKFold(n_splits=N_DONOR_FOLDS)
    for fold, (train, test) in enumerate(splitter.split(reference_values, labels, donors)):
        if np.unique(labels[train]).size != 2:
            raise ValueError(f"Both training classes are required in donor fold {fold}")
        mean = reference_values[train].mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = reference_values[train].std(axis=0, dtype=np.float64).astype(np.float32)
        scale[~np.isfinite(scale) | (scale <= 0)] = 1.0
        train_scaled = standardized(reference_values[train], mean, scale)
        rank = min(PCA_RANK, train_scaled.shape[0] - 1, train_scaled.shape[1])
        pca = PCA(n_components=rank, svd_solver="randomized", random_state=SEED)
        train_scores = pca.fit_transform(train_scaled)
        classifier = LogisticRegression(
            class_weight="balanced",
            solver="liblinear",
            random_state=SEED,
            max_iter=2_000,
        )
        classifier.fit(train_scores, (labels[train] == positive).astype(int))
        margin_scale = float(np.std(classifier.decision_function(train_scores), ddof=1))
        if not np.isfinite(margin_scale) or margin_scale <= 0:
            raise ValueError(f"Invalid margin scale in donor fold {fold}")
        models[str(fold)] = (test, mean, scale, pca, classifier, margin_scale)
    return models


def project_out_of_donor(values: np.ndarray, models: dict[str, tuple]) -> np.ndarray:
    result = np.full(values.shape[0], np.nan, dtype=np.float64)
    for test, mean, scale, pca, classifier, margin_scale in models.values():
        transformed = standardized(values[test], mean, scale)
        result[test] = classifier.decision_function(pca.transform(transformed)) / margin_scale
    if not np.isfinite(result).all():
        raise RuntimeError("Some held-out cells did not receive a projection")
    return result


def density(scores: np.ndarray, x_grid: np.ndarray) -> np.ndarray:
    if scores.size < 2 or np.std(scores, ddof=1) <= 0:
        raise ValueError("KDE requires at least two non-identical scores")
    if scores.size > MAX_KDE_CELLS_PER_CLASS:
        rng = np.random.default_rng(SEED + scores.size)
        scores = scores[rng.choice(scores.size, MAX_KDE_CELLS_PER_CLASS, replace=False)]
    return gaussian_kde(scores)(x_grid)


def save_level_plot(
    fraction: float,
    level_scores: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    x_limit: float,
) -> None:
    x_grid = np.linspace(-x_limit, x_limit, 600)
    figure, axes = plt.subplots(len(PAIRS), 1, figsize=(4.05, 7.3), sharex=True)
    for row_index, (axis, pair) in enumerate(zip(axes, PAIRS)):
        labels, scores = level_scores[pair]
        for class_name in pair:
            curve = density(scores[labels == class_name], x_grid)
            axis.fill_between(x_grid, curve, color=COLORS[class_name], alpha=0.18, linewidth=0)
            axis.plot(x_grid, curve, color=COLORS[class_name], linewidth=1.65)
        axis.axvline(0, color="#94A3B8", linewidth=0.7, linestyle=(0, (2, 2)))
        axis.text(0.015, 0.84, pair[0], transform=axis.transAxes,
                  ha="left", va="top", fontsize=8.2, fontweight="bold",
                  color=COLORS[pair[0]])
        axis.text(0.985, 0.84, pair[1], transform=axis.transAxes,
                  ha="right", va="top", fontsize=8.2, fontweight="bold",
                  color=COLORS[pair[1]])
        axis.set_xlim(-x_limit, x_limit)
        axis.set_ylim(bottom=0)
        axis.set_yticks([])
        axis.tick_params(axis="x", length=2.5, width=0.6, labelsize=6.5,
                         colors=MUTED, pad=1.5)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#CBD5E1")
        axis.spines["bottom"].set_linewidth(0.6)
        if row_index < len(PAIRS) - 1:
            axis.tick_params(axis="x", labelbottom=False)
    figure.subplots_adjust(left=0.045, right=0.99, top=0.99, bottom=0.075, hspace=0.18)
    tag = f"f{int(round(100 * fraction)):03d}"
    figure.savefig(OUTPUT / f"02C_separation_{tag}.png", dpi=600, facecolor="white")
    figure.savefig(OUTPUT / f"02C_separation_{tag}.pdf", facecolor="white")
    plt.close(figure)


def save_review_overview(fractions: list[float]) -> None:
    figure, axes = plt.subplots(1, len(fractions), figsize=(12, 5.7))
    for axis, fraction in zip(axes, fractions):
        tag = f"f{int(round(100 * fraction)):03d}"
        image = plt.imread(OUTPUT / f"02C_separation_{tag}.png")
        axis.imshow(image)
        axis.set_title(f"{fraction:.2g} I", fontsize=10, fontweight="bold", color=INK)
        axis.axis("off")
    figure.subplots_adjust(left=0.005, right=0.995, top=0.89, bottom=0.005, wspace=0.02)
    figure.savefig(OUTPUT / "02C_review_overview.png", dpi=250, facecolor="white")
    plt.close(figure)


def main() -> None:
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    OUTPUT.mkdir(parents=True)

    counts = sparse.load_npz(COUNT_MATRIX).tocsr().astype(np.int32)
    metadata = pd.read_csv(METADATA, dtype=str)
    if counts.shape != (len(metadata), 2_000):
        raise RuntimeError("Unexpected uncapped all-cell 16h matrix or metadata shape")
    if set(metadata["Time_point"].astype(str)) != {TIME_POINT}:
        raise RuntimeError("The all-donor intermediate is not restricted to 16h")

    labels_16h = metadata["Cell_type"].astype(str).to_numpy()
    donors_16h = metadata["Donor"].astype(str).to_numpy()
    cells_16h = metadata["cell_id"].astype(str).to_numpy()

    counts_table = pd.crosstab(donors_16h, labels_16h).reindex(
        columns=CELL_TYPES, fill_value=0
    )
    counts_table.loc["Total"] = counts_table.sum(axis=0)
    counts_table.to_csv(OUTPUT / "02C_cell_counts_16h.csv")
    if (counts_table.loc["Total"] == 0).any():
        raise RuntimeError("At least one requested 16h cell type is absent")

    selected = pd.read_csv(SELECTED_DEPTHS).sort_values("level_index")
    required_columns = {
        "target_information_fraction_of_full_depth",
        "sampling_rate_of_query_pool",
        "seed",
    }
    if not required_columns.issubset(selected.columns) or len(selected) != 4:
        raise RuntimeError("Panel B selected-depth table is incomplete")
    selected.to_csv(OUTPUT / "02C_selected_depths.csv", index=False)

    split_rng = np.random.default_rng(SEED)
    reference = counts.copy()
    reference.data = split_rng.binomial(reference.data, REFERENCE_PROBABILITY).astype(np.int32)
    reference.eliminate_zeros()
    query_pool = (counts - reference).tocsr()
    query_pool.eliminate_zeros()
    if (reference + query_pool != counts).nnz:
        raise RuntimeError("Disjoint molecular split does not reconstruct source counts")
    reference_values = log_normalize_dense(reference)

    pair_masks: dict[tuple[str, str], np.ndarray] = {}
    pair_models: dict[tuple[str, str], dict[str, tuple]] = {}
    for pair in PAIRS:
        use = np.isin(labels_16h, pair)
        labels = labels_16h[use]
        donors = donors_16h[use]
        donor_table = pd.crosstab(donors, labels)
        if donor_table.shape[1] != 2 or set(donor_table.columns) != set(pair):
            raise RuntimeError(f"Both classes are required for {pair}")
        pair_masks[pair] = use
        pair_models[pair] = fit_donor_models(
            reference_values[use], labels, donors, positive=pair[1]
        )

    metric_rows: list[dict] = []
    score_frames: list[pd.DataFrame] = []
    scores_by_level: dict[float, dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]] = {}
    for row in selected.itertuples(index=False):
        fraction = float(row.target_information_fraction_of_full_depth)
        rate = float(row.sampling_rate_of_query_pool)
        seed = int(row.seed)
        query = thin_counts(query_pool, rate, seed)
        totals_16h = np.asarray(query.sum(axis=1)).ravel()
        values_16h = log_normalize_dense(query)
        scores_by_level[fraction] = {}
        for pair in PAIRS:
            use = pair_masks[pair]
            labels = labels_16h[use]
            donors = donors_16h[use]
            coverage_table = pd.crosstab(donors, labels).reindex(columns=pair, fill_value=0)
            scores = project_out_of_donor(values_16h[use], pair_models[pair])
            binary = (labels == pair[1]).astype(int)
            scores_by_level[fraction][pair] = (labels, scores)
            metric_rows.append({
                "information_fraction": fraction,
                "sampling_rate_of_query_pool": rate,
                "median_hvg_umi_16h_all": float(np.median(totals_16h)),
                "pair": f"{pair[0]} vs {pair[1]}",
                "left_class": pair[0],
                "right_class": pair[1],
                "n_left": int(np.count_nonzero(labels == pair[0])),
                "n_right": int(np.count_nonzero(labels == pair[1])),
                "n_donors": int(pd.Series(donors).nunique()),
                "n_donors_with_both_classes": int(
                    ((coverage_table[pair[0]] > 0) & (coverage_table[pair[1]] > 0)).sum()
                ),
                "roc_auc": float(roc_auc_score(binary, scores)),
                "balanced_accuracy_at_zero": float(
                    balanced_accuracy_score(binary, scores >= 0)
                ),
            })
            score_frames.append(pd.DataFrame({
                "cell_id": cells_16h[use],
                "Donor": donors,
                "Cell_type": labels,
                "pair": f"{pair[0]} vs {pair[1]}",
                "information_fraction": fraction,
                "sampling_rate_of_query_pool": rate,
                "standardized_classifier_margin": scores,
            }))
            print(
                f"I={fraction:.2f} rate={rate:.6f} pair={pair[0]}-{pair[1]} "
                f"AUC={metric_rows[-1]['roc_auc']:.3f}",
                flush=True,
            )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUTPUT / "02C_metrics.csv", index=False)
    pd.concat(score_frames, ignore_index=True).to_csv(
        OUTPUT / "02C_projection_scores.csv.gz", index=False, compression="gzip"
    )

    all_scores = np.concatenate([
        scores
        for level in scores_by_level.values()
        for _, scores in level.values()
    ])
    x_limit = float(max(2.5, np.quantile(np.abs(all_scores), 0.995) * 1.04))
    fractions = selected["target_information_fraction_of_full_depth"].astype(float).tolist()
    for fraction in fractions:
        save_level_plot(fraction, scores_by_level[fraction], x_limit)
    save_review_overview(fractions)

    config = {
        "panel": "C",
        "task": "16h one-dimensional cell-type separation",
        "pairs": [list(pair) for pair in PAIRS],
        "time_point": TIME_POINT,
        "information_fractions": fractions,
        "sampling_rates_source": str(SELECTED_DEPTHS),
        "classifier": "five-fold donor-grouped balanced logistic regression",
        "classifier_pca_rank": PCA_RANK,
        "n_donor_folds": N_DONOR_FOLDS,
        "training_view": "50% disjoint reference molecules",
        "evaluation_view": "Panel-B-rate-thinned disjoint query molecules",
        "margin_standardization": "training-reference decision score SD",
        "colors": COLORS,
        "common_symmetric_margin_limit": x_limit,
        "seed": SEED,
        "cohort": "every annotated 16h TN, TCM, TEM, and TEMRA cell; no cell cap",
        "n_donors": int(pd.Series(donors_16h).nunique()),
        "selected_cell_type_counts": {
            name: int(np.count_nonzero(labels_16h == name)) for name in COLORS
        },
    }
    (OUTPUT / "02C_config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
