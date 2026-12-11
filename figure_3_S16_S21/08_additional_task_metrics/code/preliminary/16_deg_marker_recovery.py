#!/usr/bin/env python3
"""16: Donor/condition-balanced marker-gene recovery across RNA depth."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score

from pipeline_config import OUTPUTS


INPUT = OUTPUTS / "03_testing_matrix"
HVG_INPUT = OUTPUTS / "05_scscale_hvg_matrix"
MI_INPUT = OUTPUTS / "08_clustering_task" / "08_cell_type_mi_points.csv"
OUTPUT = OUTPUTS / "16_deg_marker_recovery"

RATES = (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30,
         0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
CELL_TYPES = ("TN", "TCM", "TEM", "TEMRA", "nTreg", "Other")
REFERENCE_PROBABILITY = 0.5
SEED = 20260819
MIN_CELLS_PER_STRATUM_ARM = 3
MIN_REFERENCE_TOTAL_COUNT = 20
MIN_REFERENCE_CPM_SAMPLES = 3
MIN_REFERENCE_CPM = 1.0
MIN_POSITIVE_EFFECT_DONORS = 2
TOP_K_VALUES = (50, 100)
RANK_EVALUATION_GENES = 1_000
ELIGIBLE_MIN_TOTAL = 200
ELIGIBLE_MIN_PER_DONOR = 50

INK = "#111827"
MUTED = "#64748B"
BLUE = "#2453D4"
ORANGE = "#E87521"
LIGHT = "#F7F9FC"
HEATMAP = LinearSegmentedColormap.from_list(
    "open_blue", ["#F7F9FC", "#DCE7FA", "#91AFE9", BLUE]
)


def collapse_cell_type(value: str) -> str:
    for label in ("TEMRA", "TEM", "TCM", "TN", "nTreg"):
        if str(value).startswith(label):
            return label
    return "Other"


def thin_counts(counts: sparse.csr_matrix, fraction: float, seed: int) -> sparse.csr_matrix:
    if fraction == 1:
        return counts.copy()
    rng = np.random.default_rng(seed)
    result = counts.copy()
    result.data = rng.binomial(result.data, fraction).astype(np.int32)
    result.eliminate_zeros()
    return result


def aggregate_rows(counts: sparse.csr_matrix, groups: np.ndarray, n_groups: int) -> sparse.csr_matrix:
    membership = sparse.csr_matrix(
        (np.ones(len(groups), dtype=np.float32), (groups, np.arange(len(groups)))),
        shape=(n_groups, len(groups)),
    )
    result = (membership @ counts).tocsr()
    result.eliminate_zeros()
    return result


def log2_cpm(matrix: sparse.csr_matrix) -> np.ndarray:
    libraries = np.asarray(matrix.sum(axis=1)).ravel().astype(np.float64)
    if np.any(libraries <= 0):
        raise ValueError("At least one pseudobulk library has zero molecules")
    values = matrix.astype(np.float64).multiply((1_000_000.0 / libraries)[:, None])
    values.data = np.log2(1.0 + values.data)
    return values.toarray()


def balanced_effects(
    counts: sparse.csr_matrix,
    labels: np.ndarray,
    donors: np.ndarray,
    strata: np.ndarray,
    n_strata: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, object]]]:
    stratum_counts = aggregate_rows(counts, strata, n_strata)
    total_cells = np.bincount(strata, minlength=n_strata)
    effects: dict[str, np.ndarray] = {}
    effects_by_donor: dict[str, np.ndarray] = {}
    support_rows: list[dict[str, object]] = []

    for cell_type in CELL_TYPES:
        target_mask = labels == cell_type
        target_cells = np.bincount(strata[target_mask], minlength=n_strata)
        valid = (target_cells >= MIN_CELLS_PER_STRATUM_ARM) & (
            total_cells - target_cells >= MIN_CELLS_PER_STRATUM_ARM
        )
        valid_ids = np.flatnonzero(valid)
        if len(valid_ids) == 0:
            raise ValueError(f"No valid donor-condition strata for {cell_type}")

        target_by_stratum = aggregate_rows(
            counts[target_mask], strata[target_mask], n_strata
        )[valid_ids]
        rest_by_stratum = (stratum_counts[valid_ids] - target_by_stratum).tocsr()
        contrast = log2_cpm(target_by_stratum) - log2_cpm(rest_by_stratum)

        # Conditions are averaged within donor first, then donors receive equal weight.
        valid_donors = donors[valid_ids]
        donor_effects = np.vstack([
            contrast[valid_donors == donor].mean(axis=0)
            for donor in np.unique(valid_donors)
        ])
        effects[cell_type] = donor_effects.mean(axis=0)
        effects_by_donor[cell_type] = donor_effects
        support_rows.append({
            "Cell_type": cell_type,
            "valid_donor_condition_strata": int(len(valid_ids)),
            "represented_donors": int(len(np.unique(valid_donors))),
            "minimum_target_cells_in_valid_stratum": int(target_cells[valid].min()),
            "maximum_target_cells_in_valid_stratum": int(target_cells[valid].max()),
        })
    return effects, effects_by_donor, support_rows


def target_expression_support(
    counts: sparse.csr_matrix,
    labels: np.ndarray,
    strata: np.ndarray,
    n_strata: int,
) -> dict[str, np.ndarray]:
    """Reference-only marker support from target pseudobulks."""
    support: dict[str, np.ndarray] = {}
    for cell_type in CELL_TYPES:
        target = labels == cell_type
        target_cells = np.bincount(strata[target], minlength=n_strata)
        valid_ids = np.flatnonzero(target_cells >= MIN_CELLS_PER_STRATUM_ARM)
        target_counts = aggregate_rows(counts[target], strata[target], n_strata)[valid_ids]
        libraries = np.asarray(target_counts.sum(axis=1)).ravel().astype(np.float64)
        cpm = target_counts.astype(np.float64).multiply((1_000_000.0 / libraries)[:, None])
        supported_samples = np.asarray((cpm >= MIN_REFERENCE_CPM).sum(axis=0)).ravel()
        total_target_count = np.asarray(target_counts.sum(axis=0)).ravel()
        support[cell_type] = (supported_samples >= MIN_REFERENCE_CPM_SAMPLES) & (
            total_target_count >= MIN_REFERENCE_TOTAL_COUNT
        )
    return support


def safe_correlation(left: np.ndarray, right: np.ndarray, method: str) -> float:
    if np.std(left) == 0 or np.std(right) == 0:
        return np.nan
    if method == "pearson":
        return float(pearsonr(left, right).statistic)
    return float(spearmanr(left, right).statistic)


def heatmap(
    frame: pd.DataFrame,
    value: str,
    title: str,
    subtitle: str,
    stem: str,
    cell_order: list[str],
    cell_labels: dict[str, str],
    vmin: float = 0.0,
    vmax: float = 1.0,
) -> None:
    pivot = frame.pivot(index="Cell_type", columns="median_hvg_umi", values=value)
    pivot = pivot.reindex(index=cell_order)
    columns = sorted(pivot.columns)
    pivot = pivot[columns]

    figure, axis = plt.subplots(figsize=(13.2, 5.8))
    image = axis.imshow(pivot.to_numpy(), cmap=HEATMAP, vmin=vmin, vmax=vmax, aspect="auto")
    axis.set_xticks(np.arange(len(columns)), [f"{value:g}" for value in columns], fontsize=9)
    axis.set_yticks(
        np.arange(len(cell_order)), [cell_labels[value] for value in cell_order], fontsize=10
    )
    axis.set_xlabel("Median UMI per cell across the fixed 2,000 HVGs", fontsize=10, color=INK)
    axis.set_ylabel("")
    axis.set_xticks(np.arange(-0.5, len(columns), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(cell_order), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=1.5)
    axis.tick_params(which="minor", bottom=False, left=False)
    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            observed = pivot.iloc[row, column]
            if np.isfinite(observed):
                color = "white" if observed >= 0.67 * vmax else INK
                axis.text(column, row, f"{observed:.2f}", ha="center", va="center",
                          fontsize=7.6, color=color)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.028, pad=0.025)
    colorbar.ax.tick_params(labelsize=8)
    colorbar.outline.set_visible(False)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.suptitle(title, x=0.055, y=0.982, ha="left", va="top",
                    fontsize=17, fontweight="bold", color=INK)
    figure.text(0.055, 0.925, subtitle, ha="left", va="top", fontsize=9.5, color=MUTED)
    figure.text(
        0.055, 0.018,
        "* Low-support exploratory label: fewer than 200 cells overall or fewer than 50 cells in one donor.",
        ha="left", va="bottom", fontsize=8.3, color=MUTED,
    )
    figure.tight_layout(rect=(0.045, 0.07, 0.985, 0.88))
    figure.savefig(OUTPUT / f"{stem}.png", dpi=300, facecolor="white")
    figure.savefig(OUTPUT / f"{stem}.pdf", facecolor="white")
    plt.close(figure)


def metric_heatmaps(
    frame: pd.DataFrame,
    cell_order: list[str],
    cell_labels: dict[str, str],
) -> None:
    metrics = [
        ("top100_recall", "Top-100 marker recall"),
        ("marker_average_precision", "Marker average precision"),
        ("effect_spearman", "Effect-rank correlation"),
        ("reference_marker_direction_agreement", "Marker-direction agreement"),
    ]
    columns = sorted(frame["median_hvg_umi"].unique())
    figure, axes = plt.subplots(2, 2, figsize=(15.2, 9.1), sharex=True, sharey=True)
    for axis, (metric, title) in zip(axes.flat, metrics):
        pivot = frame.pivot(index="Cell_type", columns="median_hvg_umi", values=metric)
        pivot = pivot.reindex(index=cell_order, columns=columns)
        image = axis.imshow(pivot.to_numpy(), cmap=HEATMAP, vmin=0, vmax=1, aspect="auto")
        axis.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
        axis.set_xticks(np.arange(len(columns)), [f"{value:g}" for value in columns],
                        fontsize=8, rotation=45, ha="right")
        axis.set_yticks(np.arange(len(cell_order)), [cell_labels[value] for value in cell_order],
                        fontsize=9)
        axis.set_xticks(np.arange(-0.5, len(columns), 1), minor=True)
        axis.set_yticks(np.arange(-0.5, len(cell_order), 1), minor=True)
        axis.grid(which="minor", color="white", linewidth=1.0)
        axis.tick_params(which="minor", bottom=False, left=False)
        for spine in axis.spines.values():
            spine.set_visible(False)
        colorbar = figure.colorbar(image, ax=axis, fraction=0.025, pad=0.018)
        colorbar.outline.set_visible(False)
        colorbar.ax.tick_params(labelsize=7)
    figure.suptitle("Marker-gene recovery across RNA depth", x=0.045, y=0.99,
                    ha="left", va="top", fontsize=18, fontweight="bold", color=INK)
    figure.text(
        0.045, 0.955,
        "Independent reference and query molecules; donor- and condition-balanced cell type versus rest effects",
        ha="left", va="top", fontsize=9.5, color=MUTED,
    )
    figure.text(0.5, 0.02, "Median UMI per cell across the fixed 2,000 HVGs",
                ha="center", fontsize=10, color=INK)
    figure.text(
        0.045, 0.005,
        "* Low-support exploratory label: fewer than 200 cells overall or fewer than 50 cells in one donor.",
        ha="left", va="bottom", fontsize=8.2, color=MUTED,
    )
    figure.tight_layout(rect=(0.035, 0.055, 0.985, 0.925), h_pad=1.6, w_pad=1.0)
    figure.savefig(OUTPUT / "16_marker_recovery_metric_heatmaps.png", dpi=300, facecolor="white")
    figure.savefig(OUTPUT / "16_marker_recovery_metric_heatmaps.pdf", facecolor="white")
    plt.close(figure)


def plot_recovery_vs_mi(frame: pd.DataFrame, eligibility: pd.DataFrame) -> None:
    mi = pd.read_csv(MI_INPUT)[["sampling_rate_of_query_pool", "I_empirical"]]
    merged = frame.merge(mi, on="sampling_rate_of_query_pool", validate="many_to_one")
    eligible = set(eligibility.loc[eligibility["publication_eligible"], "Cell_type"])
    plot_data = merged[merged["Cell_type"].isin(eligible)]
    summary = plot_data.groupby(
        ["sampling_rate_of_query_pool", "median_hvg_umi", "I_empirical"], as_index=False
    )["top100_recall"].mean()
    rho = spearmanr(summary["I_empirical"], summary["top100_recall"]).statistic

    figure, axis = plt.subplots(figsize=(7.3, 5.8))
    axis.plot(summary["I_empirical"], summary["top100_recall"], color=BLUE,
              linewidth=1.8, marker="o", markersize=5.2, markeredgecolor="white",
              markeredgewidth=0.8)
    for row in summary.itertuples():
        if row.Index in (0, len(summary) - 1):
            axis.annotate(f"{row.median_hvg_umi:g} UMI", (row.I_empirical, row.top100_recall),
                          xytext=(6, 5), textcoords="offset points", fontsize=8, color=MUTED)
    axis.set_xlabel("Empirical RNA–cell-type MI", fontsize=10)
    axis.set_ylabel("Mean top-100 marker recall", fontsize=10)
    axis.set_ylim(0, max(0.45, float(summary["top100_recall"].max()) + 0.05))
    axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_title("Marker recovery tracks cell-type information", loc="left",
                   fontsize=15, fontweight="bold", color=INK, pad=30)
    axis.text(0, 1.045, f"Publication-eligible labels: TN, TCM, TEM · Spearman ρ = {rho:.3f}",
              transform=axis.transAxes, fontsize=9.3, color=MUTED)
    figure.tight_layout()
    figure.savefig(OUTPUT / "16_marker_recovery_vs_cell_type_mi.png", dpi=300, facecolor="white")
    figure.savefig(OUTPUT / "16_marker_recovery_vs_cell_type_mi.pdf", facecolor="white")
    plt.close(figure)
    summary.to_csv(OUTPUT / "16_eligible_mean_recovery_vs_mi.csv", index=False)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    counts = sparse.load_npz(INPUT / "03_counts_all_genes.npz").tocsr().astype(np.int32)
    metadata = pd.read_csv(INPUT / "03_metadata.csv.gz", dtype={"cell_id": str})
    genes = pd.read_csv(INPUT / "03_genes.csv")
    hvg_genes = pd.read_csv(HVG_INPUT / "05_genes.csv.gz")["gene"].astype(str)
    if counts.shape != (len(metadata), len(genes)):
        raise ValueError("All-gene count matrix is not aligned to metadata and genes")
    if metadata["cell_id"].duplicated().any() or genes["index"].duplicated().any():
        raise ValueError("Cell or gene identifiers are not unique")

    labels = metadata["Cell_population"].astype(str).map(collapse_cell_type).to_numpy()
    donors_by_cell = metadata["Donor"].astype(str).to_numpy()
    stratum_text = metadata["Donor"].astype(str) + "|" + metadata["condition"].astype(str)
    stratum_codes, stratum_names = pd.factorize(stratum_text, sort=True)
    stratum_donors = np.array([value.split("|", 1)[0] for value in stratum_names])
    n_strata = len(stratum_names)
    if set(np.unique(labels)) != set(CELL_TYPES) or n_strata != 18:
        raise ValueError("Unexpected collapsed labels or donor-condition strata")

    donor_counts = pd.crosstab(pd.Series(labels, name="Cell_type"),
                               pd.Series(donors_by_cell, name="Donor")).reindex(CELL_TYPES)
    eligibility = donor_counts.reset_index()
    donor_columns = list(donor_counts.columns)
    eligibility["total_cells"] = eligibility[donor_columns].sum(axis=1)
    eligibility["minimum_cells_per_donor"] = eligibility[donor_columns].min(axis=1)
    eligibility["publication_eligible"] = (
        (eligibility["total_cells"] >= ELIGIBLE_MIN_TOTAL)
        & (eligibility["minimum_cells_per_donor"] >= ELIGIBLE_MIN_PER_DONOR)
    )
    eligibility.to_csv(OUTPUT / "16_cell_type_eligibility.csv", index=False)

    gene_lookup = pd.Series(np.arange(len(genes)), index=genes["index"].astype(str))
    missing_hvg = hvg_genes[~hvg_genes.isin(gene_lookup.index)]
    if len(missing_hvg):
        raise ValueError(f"Missing {len(missing_hvg)} frozen HVGs from all-gene matrix")
    hvg_indices = gene_lookup.loc[hvg_genes].to_numpy(dtype=int)

    split_rng = np.random.default_rng(SEED + 16)
    reference = counts.copy()
    reference.data = split_rng.binomial(reference.data, REFERENCE_PROBABILITY).astype(np.int32)
    reference.eliminate_zeros()
    query_pool = (counts - reference).tocsr()
    query_pool.eliminate_zeros()
    if (reference + query_pool != counts).nnz:
        raise ValueError("Disjoint all-gene molecular views do not reconstruct full counts")

    # The fixed testable-gene universe is defined from reference molecules only.
    stratum_reference = aggregate_rows(reference, stratum_codes, n_strata)
    stratum_library = np.asarray(stratum_reference.sum(axis=1)).ravel()
    reference_cpm = stratum_reference.astype(np.float64).multiply(
        (1_000_000.0 / stratum_library)[:, None]
    )
    cpm_support = np.asarray((reference_cpm >= MIN_REFERENCE_CPM).sum(axis=0)).ravel()
    reference_total = np.asarray(reference.sum(axis=0)).ravel()
    universe = (reference_total >= MIN_REFERENCE_TOTAL_COUNT) & (
        cpm_support >= MIN_REFERENCE_CPM_SAMPLES
    )
    universe_indices = np.flatnonzero(universe)
    if len(universe_indices) < RANK_EVALUATION_GENES:
        raise ValueError(f"Only {len(universe_indices)} genes passed the reference-only filter")

    reference_effects, reference_donor_effects, reference_support = balanced_effects(
        reference, labels, stratum_donors, stratum_codes, n_strata
    )
    reference_target_support = target_expression_support(
        reference, labels, stratum_codes, n_strata
    )
    reference_markers: dict[str, dict[int, np.ndarray]] = {}
    reference_rank_sets: dict[str, np.ndarray] = {}
    marker_rows: list[dict[str, object]] = []
    for cell_type in CELL_TYPES:
        effect = reference_effects[cell_type]
        ordered = universe_indices[np.argsort(effect[universe_indices])[::-1]]
        consistent = np.sum(reference_donor_effects[cell_type] > 0, axis=0) >= MIN_POSITIVE_EFFECT_DONORS
        candidate = reference_target_support[cell_type] & consistent & (effect > 0)
        positive = ordered[candidate[ordered]]
        if len(positive) < max(TOP_K_VALUES):
            raise ValueError(f"Fewer than 100 positive reference markers for {cell_type}")
        reference_markers[cell_type] = {k: positive[:k] for k in TOP_K_VALUES}
        reference_rank_sets[cell_type] = universe_indices[
            np.argsort(np.abs(effect[universe_indices]))[::-1][:RANK_EVALUATION_GENES]
        ]
        for rank, gene_index in enumerate(positive[:max(TOP_K_VALUES)], 1):
            marker_rows.append({
                "Cell_type": cell_type, "rank": rank,
                "gene": str(genes.iloc[gene_index]["index"]),
                "gene_id": str(genes.iloc[gene_index]["gene_ids"]),
                "reference_balanced_log2cpm_difference": float(effect[gene_index]),
                "donors_with_positive_effect": int(np.sum(
                    reference_donor_effects[cell_type][:, gene_index] > 0
                )),
            })
    pd.DataFrame(marker_rows).to_csv(OUTPUT / "16_reference_top100_markers.csv", index=False)

    metric_rows: list[dict[str, object]] = []
    effect_rows: list[pd.DataFrame] = []
    query_marker_rows: list[dict[str, object]] = []
    reference_marker_effect_rows: list[pd.DataFrame] = []
    depth_rows: list[dict[str, object]] = []
    for rate_index, rate in enumerate(RATES):
        seed = SEED + 160_000 + 10_000 * rate_index + 1
        query = thin_counts(query_pool, rate, seed)
        hvg_totals = np.asarray(query[:, hvg_indices].sum(axis=1)).ravel()
        median_hvg_umi = float(np.median(hvg_totals))
        query_effects, _, query_support = balanced_effects(
            query, labels, stratum_donors, stratum_codes, n_strata
        )
        if query_support != reference_support:
            raise ValueError("Cell-count support unexpectedly changed with molecular thinning")
        depth_rows.append({
            "sampling_rate_of_query_pool": rate,
            "median_hvg_umi": median_hvg_umi,
            "mean_hvg_umi": float(np.mean(hvg_totals)),
            "zero_hvg_umi_cells": int(np.count_nonzero(hvg_totals == 0)),
        })
        for cell_type in CELL_TYPES:
            reference_effect = reference_effects[cell_type]
            query_effect = query_effects[cell_type]
            query_order = universe_indices[np.argsort(query_effect[universe_indices])[::-1]]
            query_positive = query_order[query_effect[query_order] > 0]
            for rank, gene_index in enumerate(query_positive[:100], 1):
                query_marker_rows.append({
                    "Cell_type": cell_type,
                    "sampling_rate_of_query_pool": rate,
                    "median_hvg_umi": median_hvg_umi,
                    "rank": rank,
                    "gene": str(genes.iloc[gene_index]["index"]),
                    "query_balanced_log2cpm_difference": float(query_effect[gene_index]),
                })
            reference_top100 = reference_markers[cell_type][100]
            reference_marker_effect_rows.append(pd.DataFrame({
                "Cell_type": cell_type,
                "sampling_rate_of_query_pool": rate,
                "median_hvg_umi": median_hvg_umi,
                "gene": genes.iloc[reference_top100]["index"].astype(str).to_numpy(),
                "reference_balanced_log2cpm_difference": reference_effect[reference_top100],
                "query_balanced_log2cpm_difference": query_effect[reference_top100],
            }))
            binary_reference_markers = np.isin(universe_indices, reference_top100).astype(int)
            row: dict[str, object] = {
                "Cell_type": cell_type,
                "sampling_rate_of_query_pool": rate,
                "median_hvg_umi": median_hvg_umi,
                "marker_average_precision": float(average_precision_score(
                    binary_reference_markers, query_effect[universe_indices]
                )),
                "reference_marker_direction_agreement": float(np.mean(
                    query_effect[reference_top100] > 0
                )),
                "n_positive_query_effect_genes": int(len(query_positive)),
                "n_testable_genes": int(len(universe_indices)),
            }
            for k in TOP_K_VALUES:
                query_top = query_positive[:k]
                reference_top = reference_markers[cell_type][k]
                row[f"top{k}_recall"] = float(len(np.intersect1d(query_top, reference_top)) / k)
            rank_set = reference_rank_sets[cell_type]
            row["effect_spearman"] = safe_correlation(
                reference_effect[rank_set], query_effect[rank_set], "spearman"
            )
            row["effect_pearson"] = safe_correlation(
                reference_effect[rank_set], query_effect[rank_set], "pearson"
            )
            metric_rows.append(row)
            effect_rows.append(pd.DataFrame({
                "Cell_type": cell_type,
                "sampling_rate_of_query_pool": rate,
                "median_hvg_umi": median_hvg_umi,
                "gene": genes.iloc[rank_set]["index"].astype(str).to_numpy(),
                "reference_balanced_log2cpm_difference": reference_effect[rank_set],
                "query_balanced_log2cpm_difference": query_effect[rank_set],
            }))
        print(f"rate={rate:.3f} median_HVG_UMI={median_hvg_umi:g}", flush=True)

    metrics = pd.DataFrame(metric_rows).merge(
        eligibility[["Cell_type", "total_cells", "minimum_cells_per_donor", "publication_eligible"]],
        on="Cell_type", validate="many_to_one"
    )
    metrics.to_csv(OUTPUT / "16_marker_recovery_metrics.csv", index=False)
    pd.concat(effect_rows, ignore_index=True).to_csv(
        OUTPUT / "16_reference_informative_gene_effects.csv.gz", index=False
    )
    pd.DataFrame(query_marker_rows).to_csv(
        OUTPUT / "16_query_top100_markers.csv.gz", index=False
    )
    pd.concat(reference_marker_effect_rows, ignore_index=True).to_csv(
        OUTPUT / "16_reference_marker_effects_by_depth.csv.gz", index=False
    )
    pd.DataFrame(depth_rows).to_csv(OUTPUT / "16_depth_summary.csv", index=False)
    pd.DataFrame(reference_support).to_csv(OUTPUT / "16_reference_stratum_support.csv", index=False)

    mean_recovery = metrics.groupby("Cell_type")["top100_recall"].mean().sort_values(ascending=False)
    cell_order = mean_recovery.index.tolist()
    eligibility_indexed = eligibility.set_index("Cell_type")
    cell_labels = {
        cell_type: (
            f"{cell_type} (n={int(eligibility_indexed.loc[cell_type, 'total_cells']):,})"
            + ("*" if not eligibility_indexed.loc[cell_type, "publication_eligible"] else "")
        )
        for cell_type in CELL_TYPES
    }
    heatmap(
        metrics, "top100_recall", "Top-100 marker-gene recovery across RNA depth",
        "Full-depth reference and thinned query use disjoint molecules; rows ordered by mean recovery",
        "16_top100_marker_recovery_heatmap", cell_order, cell_labels,
    )
    metric_heatmaps(metrics, cell_order, cell_labels)
    plot_recovery_vs_mi(metrics, eligibility)

    manifest = {
        "analysis": "independent-molecule marker-gene recovery",
        "n_cells": int(counts.shape[0]),
        "n_genes_input": int(counts.shape[1]),
        "n_testable_genes_reference_only": int(len(universe_indices)),
        "cell_types": list(CELL_TYPES),
        "publication_eligible_cell_types": eligibility.loc[
            eligibility["publication_eligible"], "Cell_type"
        ].tolist(),
        "low_support_cell_types": eligibility.loc[
            ~eligibility["publication_eligible"], "Cell_type"
        ].tolist(),
        "eligibility_rule": {
            "minimum_total_cells": ELIGIBLE_MIN_TOTAL,
            "minimum_cells_in_each_donor": ELIGIBLE_MIN_PER_DONOR,
        },
        "molecular_split": {"reference_probability": REFERENCE_PROBABILITY, "seed": SEED + 16},
        "sampling_rates_of_query_pool": list(RATES),
        "n_thinning_replicates": 1,
        "effect_definition": (
            "target-versus-rest log2(CPM+1), averaged across conditions within donor, "
            "then averaged equally across donors"
        ),
        "minimum_cells_per_donor_condition_arm": MIN_CELLS_PER_STRATUM_ARM,
        "gene_universe": {
            "defined_from_reference_only": True,
            "minimum_total_reference_count": MIN_REFERENCE_TOTAL_COUNT,
            "minimum_reference_cpm": MIN_REFERENCE_CPM,
            "minimum_pseudobulk_samples_at_cpm": MIN_REFERENCE_CPM_SAMPLES,
            "minimum_positive_effect_donors": MIN_POSITIVE_EFFECT_DONORS,
            "target_expression_support_required": True,
        },
        "reference_marker_sets": list(TOP_K_VALUES),
        "rank_evaluation_genes": RANK_EVALUATION_GENES,
        "primary_metric": "top100_recall",
    }
    (OUTPUT / "16_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
