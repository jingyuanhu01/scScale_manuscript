#!/usr/bin/env python3
"""26: Donor-held-out pseudotime prediction metrics across RNA depth."""

from __future__ import annotations

import gzip
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from scipy.stats import kendalltau, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

from pipeline_config import OUTPUTS


INPUT = OUTPUTS / "05_scscale_hvg_matrix"
METADATA = OUTPUTS / "03_testing_matrix" / "03_metadata.csv.gz"
PUBLISHED_METADATA = OUTPUTS / "04_basic_umap" / "04_umap_coordinates_metadata.csv.gz"
DEPTH_POINTS = OUTPUTS / "24_published_pseudotime_task" / "24_published_pseudotime_mi_points.csv"
OUTPUT = OUTPUTS / "26_pseudotime_native_metrics"

RATES = (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30,
         0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
REFERENCE_PROBABILITY = 0.5
N_REPLICATES = 3
PCA_RANK = 50
RIDGE_ALPHAS = np.logspace(-2, 5, 15)
SEED = 20260819

INK = "#111827"
MUTED = "#64748B"
GRID = "#E5E7EB"
BLUE = "#2453D4"

METRICS = {
    "spearman_rho": {
        "label": "Spearman correlation",
        "direction": "higher is better",
        "baseline": 0.0,
    },
    "concordance_index": {
        "label": "Concordance index",
        "direction": "higher is better",
        "baseline": 0.5,
    },
    "normalized_rmse": {
        "label": "Normalized RMSE",
        "direction": "lower is better",
        "baseline": None,
    },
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


def standardization(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = values.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = values.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[~np.isfinite(scale) | (scale <= 0)] = 1.0
    return mean, scale


def standardize(values: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    result = (values - mean) / scale
    return np.clip(result, -10.0, 10.0, out=result)


def choose_alpha_by_donor(
    values: np.ndarray, target: np.ndarray, donors: np.ndarray, outer_held_out: str,
) -> tuple[float, pd.DataFrame]:
    """Select alpha using the two training donors only, each held out once."""
    training_donors = sorted(np.unique(donors[donors != outer_held_out]))
    if len(training_donors) != 2:
        raise ValueError("Exactly two inner training donors are required")
    losses = {float(alpha): 0.0 for alpha in RIDGE_ALPHAS}
    counts = {float(alpha): 0 for alpha in RIDGE_ALPHAS}
    audit_rows: list[dict[str, float | int | str]] = []
    for inner_held_out in training_donors:
        inner_train = (donors != outer_held_out) & (donors != inner_held_out)
        inner_test = donors == inner_held_out
        mean, scale = standardization(values[inner_train])
        pca = PCA(n_components=PCA_RANK, svd_solver="randomized", random_state=SEED)
        train_scores = pca.fit_transform(standardize(values[inner_train], mean, scale))
        test_scores = pca.transform(standardize(values[inner_test], mean, scale))
        for alpha in RIDGE_ALPHAS:
            model = Ridge(alpha=float(alpha))
            model.fit(train_scores, target[inner_train])
            predicted = model.predict(test_scores)
            squared_error = float(np.square(predicted - target[inner_test]).sum())
            losses[float(alpha)] += squared_error
            counts[float(alpha)] += int(np.count_nonzero(inner_test))
            audit_rows.append({
                "outer_held_out_donor": str(outer_held_out),
                "inner_held_out_donor": str(inner_held_out),
                "alpha": float(alpha),
                "n_validation_cells": int(np.count_nonzero(inner_test)),
                "validation_rmse": float(np.sqrt(squared_error / np.count_nonzero(inner_test))),
            })
    pooled_mse = {alpha: losses[alpha] / counts[alpha] for alpha in losses}
    selected = min(RIDGE_ALPHAS, key=lambda alpha: (pooled_mse[float(alpha)], -float(alpha)))
    audit = pd.DataFrame(audit_rows)
    audit["pooled_validation_rmse"] = audit["alpha"].map(
        {alpha: float(np.sqrt(value)) for alpha, value in pooled_mse.items()}
    )
    audit["selected"] = np.isclose(audit["alpha"], float(selected))
    return float(selected), audit


def fit_outer_models(
    reference_values: np.ndarray, target: np.ndarray, donors: np.ndarray,
) -> tuple[dict[str, tuple], pd.DataFrame]:
    models: dict[str, tuple] = {}
    audit_frames = []
    for held_out in sorted(np.unique(donors)):
        train = donors != held_out
        test = ~train
        alpha, audit = choose_alpha_by_donor(reference_values, target, donors, str(held_out))
        audit_frames.append(audit)
        mean, scale = standardization(reference_values[train])
        pca = PCA(n_components=PCA_RANK, svd_solver="randomized", random_state=SEED)
        train_scores = pca.fit_transform(standardize(reference_values[train], mean, scale))
        model = Ridge(alpha=alpha)
        model.fit(train_scores, target[train])
        models[str(held_out)] = (test, mean, scale, pca, model, alpha)
    return models, pd.concat(audit_frames, ignore_index=True)


def predict_out_of_donor(values: np.ndarray, models: dict[str, tuple]) -> np.ndarray:
    predictions = np.full(values.shape[0], np.nan, dtype=np.float64)
    for test, mean, scale, pca, model, _ in models.values():
        scores = pca.transform(standardize(values[test], mean, scale))
        predictions[test] = model.predict(scores)
    if not np.isfinite(predictions).all():
        raise RuntimeError("Some held-out cells did not receive a pseudotime prediction")
    return predictions


def donor_metrics(target: np.ndarray, predicted: np.ndarray, global_sd: float) -> dict[str, float]:
    rho = float(spearmanr(target, predicted).statistic)
    tau = float(kendalltau(target, predicted, variant="b").statistic)
    rmse = float(np.sqrt(mean_squared_error(target, predicted)))
    return {
        "spearman_rho": rho,
        "kendall_tau_b": tau,
        "concordance_index": 0.5 * (tau + 1.0),
        "rmse": rmse,
        "normalized_rmse": rmse / global_sd,
        "r_squared": float(r2_score(target, predicted)),
    }


def plot_metrics(long_points: pd.DataFrame, baseline_nrmse: float) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(12.8, 4.4), sharex=True)
    summary = (
        long_points.groupby(["metric", "median_hvg_umi"], as_index=False)["value"]
        .agg(mean="mean", sd="std", minimum="min", maximum="max")
    )
    for axis, (metric, definition) in zip(axes, METRICS.items()):
        observed = long_points.loc[long_points["metric"] == metric]
        fitted = summary.loc[summary["metric"] == metric].sort_values("median_hvg_umi")
        for (_, _), group in observed.groupby(["held_out_donor", "replicate"]):
            axis.plot(group["median_hvg_umi"], group["value"], color=BLUE,
                      linewidth=0.65, alpha=0.13, zorder=1)
        axis.fill_between(
            fitted["median_hvg_umi"].to_numpy(),
            (fitted["mean"] - fitted["sd"]).to_numpy(),
            (fitted["mean"] + fitted["sd"]).to_numpy(),
            color=BLUE, alpha=0.13, linewidth=0, zorder=2,
        )
        axis.plot(fitted["median_hvg_umi"], fitted["mean"], color=BLUE,
                  linewidth=2.4, marker="o", markersize=4.5,
                  markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        baseline = definition["baseline"]
        if metric == "normalized_rmse":
            baseline = baseline_nrmse
        axis.axhline(float(baseline), color="#94A3B8", linewidth=0.9,
                     linestyle=":", zorder=0)
        axis.set_title(definition["label"], loc="left", fontsize=11,
                       fontweight="bold", color=INK)
        axis.text(0.02, 0.96, definition["direction"], transform=axis.transAxes,
                  ha="left", va="top", fontsize=8.5, color=MUTED)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.tick_params(axis="both", labelsize=8.5, colors=INK)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlim(0, 460)
        axis.set_xlabel("Median query UMI/cell", fontsize=9.5, color=INK)
    axes[0].set_ylim(min(-0.02, axes[0].get_ylim()[0]), 1.02)
    axes[1].set_ylim(0.48, 1.01)
    figure.suptitle(
        "Published pseudotime recovery across RNA depth",
        x=0.055, y=0.985, ha="left", va="top",
        fontsize=17, fontweight="bold", color=INK,
    )
    figure.text(
        0.055, 0.915,
        "Frozen leave-one-donor-out predictors · mean ± 1 SD across 3 donors × 3 thinnings · dotted rules are chance/training-mean baselines",
        ha="left", va="top", fontsize=9.1, color=MUTED,
    )
    figure.tight_layout(rect=(0.035, 0.03, 0.995, 0.85), w_pad=1.2)
    figure.savefig(OUTPUT / "26_pseudotime_metrics_over_umi.png", dpi=300, facecolor="white")
    figure.savefig(OUTPUT / "26_pseudotime_metrics_over_umi.pdf", facecolor="white")
    plt.close(figure)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "text.color": INK,
        "axes.labelcolor": INK, "pdf.fonttype": 42,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })
    with gzip.open(INPUT / "05_counts_2000_hvg_genes_by_cells.mtx.gz", "rb") as handle:
        counts = mmread(handle).tocsr().T.astype(np.int32)
    cells = pd.read_csv(INPUT / "05_cells.csv.gz", dtype={"cell_id": str})["cell_id"].to_numpy()
    metadata = pd.read_csv(METADATA, dtype={"cell_id": str}).set_index("cell_id").reindex(cells)
    published = pd.read_csv(PUBLISHED_METADATA, dtype={"cell_id": str}).set_index("cell_id").reindex(cells)
    if counts.shape != (5_868, 2_000) or len(cells) != counts.shape[0]:
        raise ValueError(f"Unexpected count-matrix shape: {counts.shape}")
    if metadata.index.has_duplicates or published.index.has_duplicates:
        raise ValueError("Cell identifiers are not unique")
    donors = metadata["Donor"].astype(str).to_numpy()
    target = pd.to_numeric(published["Activation_pseudotime"], errors="coerce").to_numpy()
    if not np.isfinite(target).all() or np.unique(donors).size != 3:
        raise ValueError("Pseudotime or donor metadata is incomplete")
    global_sd = float(np.std(target, ddof=1))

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

    print("Fitting frozen donor-held-out models on reference molecules", flush=True)
    reference_values = log_normalize_dense(reference)
    models, alpha_audit = fit_outer_models(reference_values, target, donors)
    alpha_audit.to_csv(OUTPUT / "26_ridge_alpha_selection_audit.csv", index=False)

    baseline_rows = []
    for held_out in sorted(np.unique(donors)):
        test = donors == held_out
        train = ~test
        constant = np.full(np.count_nonzero(test), np.mean(target[train]))
        rmse = float(np.sqrt(mean_squared_error(target[test], constant)))
        baseline_rows.append({
            "held_out_donor": held_out,
            "rmse": rmse,
            "normalized_rmse": rmse / global_sd,
            "r_squared": float(r2_score(target[test], constant)),
        })
    baselines = pd.DataFrame(baseline_rows)
    baselines.to_csv(OUTPUT / "26_training_mean_baselines.csv", index=False)
    baseline_nrmse = float(baselines["normalized_rmse"].mean())

    established = pd.read_csv(DEPTH_POINTS)
    established = established.sort_values(["sampling_rate_of_query_pool", "replicate"])
    if len(established) != len(RATES) * N_REPLICATES:
        raise ValueError("Unexpected established depth table")

    metric_rows = []
    prediction_frames = []
    for rate_index, rate in enumerate(RATES):
        for replicate in range(1, N_REPLICATES + 1):
            seed = SEED + 10_000 * rate_index + replicate
            query = thin_counts(query_pool, rate, seed)
            totals = np.asarray(query.sum(axis=1)).ravel()
            median_umi = float(np.median(totals))
            expected = established.loc[
                np.isclose(established["sampling_rate_of_query_pool"], rate)
                & (established["replicate"] == replicate)
            ].iloc[0]
            if median_umi != float(expected["median_hvg_umi"]):
                raise ValueError(f"Depth mismatch at rate={rate}, replicate={replicate}")
            predicted = predict_out_of_donor(log_normalize_dense(query), models)
            for donor in sorted(np.unique(donors)):
                use = donors == donor
                metrics = donor_metrics(target[use], predicted[use], global_sd)
                metric_rows.append({
                    "sampling_rate_of_query_pool": rate,
                    "replicate": replicate,
                    "seed": seed,
                    "median_hvg_umi": median_umi,
                    "held_out_donor": donor,
                    "n_cells": int(np.count_nonzero(use)),
                    "global_pseudotime_sd": global_sd,
                    "selected_ridge_alpha": float(models[str(donor)][-1]),
                    **metrics,
                })
            prediction_frames.append(pd.DataFrame({
                "cell_id": cells,
                "Donor": donors,
                "published_activation_pseudotime": target,
                "sampling_rate_of_query_pool": rate,
                "replicate": replicate,
                "median_hvg_umi": median_umi,
                "predicted_pseudotime": predicted,
            }))
            print(
                f"rate={rate:g} rep={replicate} U={median_umi:g} "
                f"rho={np.mean([row['spearman_rho'] for row in metric_rows[-3:]]):.4f} "
                f"C={np.mean([row['concordance_index'] for row in metric_rows[-3:]]):.4f} "
                f"NRMSE={np.mean([row['normalized_rmse'] for row in metric_rows[-3:]]):.4f}",
                flush=True,
            )

    donor_points = pd.DataFrame(metric_rows)
    donor_points.to_csv(OUTPUT / "26_pseudotime_metrics_by_donor.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        OUTPUT / "26_pseudotime_predictions.csv.gz", index=False, compression="gzip"
    )
    aggregate_columns = ["spearman_rho", "kendall_tau_b", "concordance_index",
                         "rmse", "normalized_rmse", "r_squared"]
    aggregate = donor_points.groupby(
        ["sampling_rate_of_query_pool", "replicate", "seed", "median_hvg_umi"],
        as_index=False,
    )[aggregate_columns].mean()
    aggregate.to_csv(OUTPUT / "26_pseudotime_metrics_aggregate.csv", index=False)
    long_points = donor_points.melt(
        id_vars=["sampling_rate_of_query_pool", "replicate", "median_hvg_umi",
                 "held_out_donor", "n_cells"],
        value_vars=list(METRICS), var_name="metric", value_name="value",
    )
    long_points["metric_label"] = long_points["metric"].map(
        {metric: definition["label"] for metric, definition in METRICS.items()}
    )
    long_points.to_csv(OUTPUT / "26_pseudotime_metrics_long.csv", index=False)

    mi = established[["sampling_rate_of_query_pool", "replicate", "I_empirical"]]
    merged = aggregate.merge(
        mi, on=["sampling_rate_of_query_pool", "replicate"], validate="one_to_one"
    )
    correlations = []
    for metric in METRICS:
        correlations.append({
            "metric": metric,
            "pearson_with_empirical_pseudotime_mi": float(merged[metric].corr(merged["I_empirical"])),
            "spearman_with_empirical_pseudotime_mi": float(
                merged[metric].corr(merged["I_empirical"], method="spearman")
            ),
        })
    pd.DataFrame(correlations).to_csv(
        OUTPUT / "26_metric_correlations_with_pseudotime_mi.csv", index=False
    )
    plot_metrics(long_points, baseline_nrmse)

    config = {
        "rates": list(RATES), "n_replicates": N_REPLICATES,
        "outer_evaluation": "leave one donor out",
        "inner_alpha_selection": "leave one of the two training donors out",
        "training_view": "full reference-molecule half only",
        "evaluation_view": "thinned disjoint query-molecule half",
        "predictor": "standardized 2000-HVG expression, PCA, ridge regression",
        "pca_rank": PCA_RANK, "ridge_alphas": RIDGE_ALPHAS.tolist(),
        "normalized_rmse_denominator": "global published-pseudotime sample SD",
        "concordance_index": "(Kendall tau-b + 1) / 2",
        "seed": SEED,
    }
    (OUTPUT / "26_config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
