#!/usr/bin/env python3
"""22: Held-out discovery counts for reference-defined markers across RNA depth."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import ttest_1samp
from statsmodels.stats.multitest import multipletests

from pipeline_config import OUTPUTS


INPUT = OUTPUTS / "03_testing_matrix"
HVG_INPUT = OUTPUTS / "05_scscale_hvg_matrix"
MARKER_INPUT = OUTPUTS / "20_deg_marker_contrast_mi"
OUTPUT = OUTPUTS / "22_deg_discovery_curves"

RATES = (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30,
         0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
CELL_TYPES = ("TN", "TCM", "TEM", "TEMRA", "nTreg", "Other")
COLORS = {
    "TN": "#2453D4",
    "TCM": "#2F9E61",
    "TEM": "#E87521",
    "TEMRA": "#C43C39",
    "nTreg": "#7851A9",
    "Other": "#6B7280",
}
N_MARKERS_PER_TYPE = 50
N_REPLICATES = 3
REFERENCE_PROBABILITY = 0.5
MIN_CELLS_PER_ARM = 3
FDR_THRESHOLD = 0.05
SEED = 20260819

INK = "#111827"
MUTED = "#64748B"
GRID = "#E5E7EB"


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


def log2_cpm(
    counts: sparse.csr_matrix,
    total_umi: np.ndarray,
    selected: np.ndarray,
    gene_indices: np.ndarray,
) -> np.ndarray:
    library = float(total_umi[selected].sum())
    if library <= 0:
        raise ValueError("A held-out pseudobulk has zero molecules")
    gene_counts = np.asarray(counts[selected][:, gene_indices].sum(axis=0)).ravel()
    return np.log2(1.0 + 1_000_000.0 * gene_counts / library)


def paired_stratum_effects(
    counts: sparse.csr_matrix,
    labels: np.ndarray,
    donors: np.ndarray,
    conditions: np.ndarray,
    cell_type: str,
    gene_indices: np.ndarray,
    total_umi: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    effects = []
    support = []
    for donor in np.unique(donors):
        for condition in np.unique(conditions):
            base = (donors == donor) & (conditions == condition)
            target = base & (labels == cell_type)
            rest = base & (labels != cell_type)
            n_target = int(np.count_nonzero(target))
            n_rest = int(np.count_nonzero(rest))
            if n_target < MIN_CELLS_PER_ARM or n_rest < MIN_CELLS_PER_ARM:
                continue
            effects.append(
                log2_cpm(counts, total_umi, target, gene_indices)
                - log2_cpm(counts, total_umi, rest, gene_indices)
            )
            support.append({
                "Cell_type": cell_type,
                "donor": donor,
                "condition": condition,
                "target_cells": n_target,
                "rest_cells": n_rest,
            })
    if len(effects) < 3:
        raise ValueError(f"Only {len(effects)} valid pseudobulk pairs for {cell_type}")
    return np.vstack(effects), support


def one_sided_pvalues(effects: np.ndarray) -> np.ndarray:
    mean_effect = effects.mean(axis=0)
    standard_deviation = effects.std(axis=0, ddof=1)
    pvalues = np.ones(effects.shape[1], dtype=float)
    variable = standard_deviation > 0
    if np.any(variable):
        pvalues[variable] = ttest_1samp(
            effects[:, variable], popmean=0.0, axis=0, alternative="greater"
        ).pvalue
    pvalues[(~variable) & (mean_effect > 0)] = 0.0
    pvalues[~np.isfinite(pvalues)] = 1.0
    return pvalues


def summarize_counts(metrics: pd.DataFrame) -> pd.DataFrame:
    return metrics.groupby(
        ["sampling_rate_of_heldout_pool", "Cell_type"], sort=False
    ).agg(
        median_hvg_umi=("median_hvg_umi", "median"),
        mean_detected=("n_detected", "mean"),
        sd_detected=("n_detected", "std"),
        min_detected=("n_detected", "min"),
        max_detected=("n_detected", "max"),
    ).reset_index()


def style_axis(axis: plt.Axes) -> None:
    axis.set_xlim(0, 455)
    axis.set_ylim(0, N_MARKERS_PER_TYPE + 1)
    axis.set_yticks(np.arange(0, N_MARKERS_PER_TYPE + 1, 10))
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=9, colors=INK)


def plot_combined(metrics: pd.DataFrame, summary: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(9.2, 6.2))
    for cell_type in CELL_TYPES:
        observed = metrics[metrics["Cell_type"] == cell_type]
        curve = summary[summary["Cell_type"] == cell_type].sort_values(
            "sampling_rate_of_heldout_pool"
        )
        axis.scatter(
            observed["median_hvg_umi"], observed["n_detected"],
            s=20, color=COLORS[cell_type], alpha=0.24, linewidths=0, zorder=2,
        )
        axis.fill_between(
            curve["median_hvg_umi"], curve["min_detected"], curve["max_detected"],
            color=COLORS[cell_type], alpha=0.08, linewidth=0,
        )
        axis.plot(
            curve["median_hvg_umi"], curve["mean_detected"],
            color=COLORS[cell_type], linewidth=2.15, marker="o", markersize=4.8,
            markeredgecolor="white", markeredgewidth=0.65, label=cell_type, zorder=3,
        )
    style_axis(axis)
    axis.set_xlabel("Median held-out UMI per cell within 2,000 HVGs", fontsize=11)
    axis.set_ylabel("Reference markers detected as DEGs (out of 50)", fontsize=11)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=6,
                frameon=False, fontsize=9, handlelength=1.7, columnspacing=1.0)
    axis.set_title("Reference-marker DEG discovery across RNA depth", loc="left",
                   fontsize=17, fontweight="bold", color=INK, pad=45)
    axis.text(
        0, 1.025,
        "Held-out target-versus-rest pseudobulks · one-sided BH FDR < 0.05 within each fixed 50-marker panel",
        transform=axis.transAxes, fontsize=9.2, color=MUTED,
    )
    figure.text(
        0.075, 0.014,
        "Lines: mean of three thinning replicates · light points: individual replicates · bands: replicate range",
        ha="left", va="bottom", fontsize=8.4, color=MUTED,
    )
    figure.tight_layout(rect=(0.035, 0.055, 0.99, 0.95))
    figure.savefig(OUTPUT / "22_deg_discovery_curves_combined.png", dpi=300, facecolor="white")
    figure.savefig(OUTPUT / "22_deg_discovery_curves_combined.pdf", facecolor="white")
    plt.close(figure)


def plot_faceted(metrics: pd.DataFrame, summary: pd.DataFrame) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(12.2, 7.8), sharex=True, sharey=True)
    for axis, cell_type in zip(axes.flat, CELL_TYPES):
        observed = metrics[metrics["Cell_type"] == cell_type]
        curve = summary[summary["Cell_type"] == cell_type].sort_values(
            "sampling_rate_of_heldout_pool"
        )
        axis.scatter(observed["median_hvg_umi"], observed["n_detected"], s=24,
                     color=COLORS[cell_type], alpha=0.28, linewidths=0)
        axis.fill_between(
            curve["median_hvg_umi"], curve["min_detected"], curve["max_detected"],
            color=COLORS[cell_type], alpha=0.12, linewidth=0,
        )
        axis.plot(curve["median_hvg_umi"], curve["mean_detected"],
                  color=COLORS[cell_type], linewidth=2.35, marker="o", markersize=4.5,
                  markeredgecolor="white", markeredgewidth=0.6)
        style_axis(axis)
        axis.set_title(cell_type, loc="left", fontsize=12, fontweight="bold",
                       color=COLORS[cell_type])
    for axis in axes[-1, :]:
        axis.set_xlabel("Median held-out UMI/cell", fontsize=10)
    for axis in axes[:, 0]:
        axis.set_ylabel("Detected markers (of 50)", fontsize=10)
    figure.suptitle("Reference-marker DEG discovery by cell type", x=0.055, y=0.985,
                    ha="left", va="top", fontsize=17, fontweight="bold", color=INK)
    figure.text(
        0.055, 0.945,
        "Held-out donor-condition pseudobulks · one-sided BH FDR < 0.05 · three thinning replicates",
        ha="left", va="top", fontsize=9.2, color=MUTED,
    )
    figure.tight_layout(rect=(0.035, 0.035, 0.99, 0.91), h_pad=1.1, w_pad=0.9)
    figure.savefig(OUTPUT / "22_deg_discovery_curves_faceted.png", dpi=300, facecolor="white")
    figure.savefig(OUTPUT / "22_deg_discovery_curves_faceted.pdf", facecolor="white")
    plt.close(figure)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    counts = sparse.load_npz(INPUT / "03_counts_all_genes.npz").tocsr()
    metadata = pd.read_csv(INPUT / "03_metadata.csv.gz", dtype={"cell_id": str})
    genes = pd.read_csv(INPUT / "03_genes.csv")
    hvg_table = pd.read_csv(HVG_INPUT / "05_genes.csv.gz")
    marker_panel = pd.read_csv(MARKER_INPUT / "20_reference_marker_panel.csv")
    mi_points = pd.read_csv(MARKER_INPUT / "20_deg_marker_mi_points.csv")
    if counts.shape != (len(metadata), len(genes)):
        raise ValueError("Count matrix dimensions do not match annotations")
    if marker_panel["gene"].nunique() != 300 or not np.all(
        marker_panel.groupby("Cell_type").size().reindex(CELL_TYPES) == N_MARKERS_PER_TYPE
    ):
        raise ValueError("Reference marker panel is not balanced at 50 unique genes per type")

    gene_lookup = pd.Series(np.arange(len(genes)), index=genes["index"].astype(str))
    hvg_indices = gene_lookup.loc[hvg_table["gene"].astype(str)].to_numpy(dtype=int)
    all_marker_indices = gene_lookup.loc[marker_panel["gene"].astype(str)].to_numpy(dtype=int)
    labels = metadata["Cell_population"].astype(str).map(collapse_cell_type).to_numpy()
    donors = metadata["Donor"].astype(str).to_numpy()
    conditions = metadata["condition"].astype(str).to_numpy()

    split_rng = np.random.default_rng(SEED + 16)
    reference = counts.copy()
    reference.data = split_rng.binomial(reference.data, REFERENCE_PROBABILITY).astype(np.int32)
    reference.eliminate_zeros()
    heldout_pool = (counts - reference).tocsr()
    heldout_pool.eliminate_zeros()

    metric_rows = []
    gene_rows = []
    pseudobulk_metadata_rows = []
    pseudobulk_count_rows = []
    support_reference = None
    for rate_index, rate in enumerate(RATES):
        for replicate in range(1, N_REPLICATES + 1):
            seed = SEED + 160_000 + 10_000 * rate_index + replicate
            heldout = thin_counts(heldout_pool, rate, seed)
            total_umi = np.asarray(heldout.sum(axis=1)).ravel()
            hvg_totals = np.asarray(heldout[:, hvg_indices].sum(axis=1)).ravel()
            median_hvg_umi = float(np.median(hvg_totals))
            support_rows = []
            for cell_type in CELL_TYPES:
                selected = marker_panel[marker_panel["Cell_type"] == cell_type].sort_values(
                    "rank"
                )
                marker_indices = gene_lookup.loc[selected["gene"].astype(str)].to_numpy(dtype=int)
                effects, support = paired_stratum_effects(
                    heldout, labels, donors, conditions, cell_type, marker_indices,
                    total_umi,
                )
                support_rows.extend(support)
                for stratum in support:
                    base = (
                        (donors == stratum["donor"])
                        & (conditions == stratum["condition"])
                    )
                    for group in ("target", "rest"):
                        if group == "target":
                            group_cells = base & (labels == cell_type)
                        else:
                            group_cells = base & (labels != cell_type)
                        sample_id = (
                            f"r{rate_index:02d}_p{replicate}_{cell_type}_"
                            f"{stratum['donor']}_{stratum['condition']}_{group}"
                        )
                        pseudobulk_metadata_rows.append({
                            "sample_id": sample_id,
                            "sampling_rate_of_heldout_pool": rate,
                            "replicate": replicate,
                            "median_hvg_umi": median_hvg_umi,
                            "Cell_type": cell_type,
                            "donor": stratum["donor"],
                            "condition": stratum["condition"],
                            "stratum": f"{stratum['donor']}__{stratum['condition']}",
                            "group": group,
                            "n_cells": int(np.count_nonzero(group_cells)),
                            "library_size_all_genes": int(total_umi[group_cells].sum()),
                        })
                        pseudobulk_count_rows.append(
                            np.asarray(
                                heldout[group_cells][:, all_marker_indices].sum(axis=0)
                            ).ravel().astype(np.int64)
                        )
                mean_effect = effects.mean(axis=0)
                pvalues = one_sided_pvalues(effects)
                rejected, qvalues, _, _ = multipletests(
                    pvalues, alpha=FDR_THRESHOLD, method="fdr_bh"
                )
                detected = rejected & (mean_effect > 0)
                metric_rows.append({
                    "sampling_rate_of_heldout_pool": rate,
                    "replicate": replicate,
                    "seed": seed,
                    "median_hvg_umi": median_hvg_umi,
                    "Cell_type": cell_type,
                    "n_reference_markers": N_MARKERS_PER_TYPE,
                    "n_valid_donor_condition_pairs": effects.shape[0],
                    "n_detected": int(np.count_nonzero(detected)),
                    "fraction_detected": float(np.mean(detected)),
                })
                for marker_index, (_, marker) in enumerate(selected.iterrows()):
                    gene_rows.append({
                        "sampling_rate_of_heldout_pool": rate,
                        "replicate": replicate,
                        "median_hvg_umi": median_hvg_umi,
                        "Cell_type": cell_type,
                        "gene": marker["gene"],
                        "reference_rank": int(marker["rank"]),
                        "mean_heldout_log2cpm_difference": float(mean_effect[marker_index]),
                        "one_sided_pvalue": float(pvalues[marker_index]),
                        "bh_qvalue_within_50": float(qvalues[marker_index]),
                        "detected": bool(detected[marker_index]),
                    })
            current_support = pd.DataFrame(support_rows).drop_duplicates().sort_values(
                ["Cell_type", "donor", "condition"]
            ).reset_index(drop=True)
            if support_reference is None:
                support_reference = current_support
            elif not current_support.equals(support_reference):
                raise ValueError("Pseudobulk cell-count support changed across molecular thinning")
            print(
                f"rate={rate:g} rep={replicate} median_HVG_UMI={median_hvg_umi:g}",
                flush=True,
            )

    metrics = pd.DataFrame(metric_rows)
    expected_depths = mi_points[
        ["sampling_rate_of_heldout_pool", "replicate", "median_hvg_umi"]
    ].drop_duplicates().sort_values(["sampling_rate_of_heldout_pool", "replicate"])
    observed_depths = metrics[
        ["sampling_rate_of_heldout_pool", "replicate", "median_hvg_umi"]
    ].drop_duplicates().sort_values(["sampling_rate_of_heldout_pool", "replicate"])
    if not np.array_equal(
        observed_depths["median_hvg_umi"].to_numpy(),
        expected_depths["median_hvg_umi"].to_numpy(),
    ):
        raise ValueError("DEG-discovery depths differ from the marker-MI series")

    summary = summarize_counts(metrics)
    metrics.to_csv(OUTPUT / "22_deg_discovery_counts.csv", index=False)
    summary.to_csv(OUTPUT / "22_deg_discovery_summary.csv", index=False)
    pd.DataFrame(gene_rows).to_csv(OUTPUT / "22_marker_gene_test_results.csv.gz", index=False)
    if support_reference is None:
        raise ValueError("No pseudobulk support was recorded")
    support_reference.to_csv(OUTPUT / "22_pseudobulk_support.csv", index=False)
    pseudobulk_metadata = pd.DataFrame(pseudobulk_metadata_rows)
    pseudobulk_counts = pd.DataFrame(
        np.vstack(pseudobulk_count_rows), columns=marker_panel["gene"].astype(str)
    )
    pseudobulk_counts.insert(0, "sample_id", pseudobulk_metadata["sample_id"])
    if pseudobulk_metadata["sample_id"].duplicated().any() or \
            not np.array_equal(
                pseudobulk_counts["sample_id"].to_numpy(),
                pseudobulk_metadata["sample_id"].to_numpy(),
            ):
        raise ValueError("Pseudobulk sample identifiers are duplicated or misaligned")
    pseudobulk_metadata.to_csv(OUTPUT / "22_pseudobulk_sample_metadata.csv.gz", index=False)
    pseudobulk_counts.to_csv(OUTPUT / "22_pseudobulk_marker_counts.csv.gz", index=False)
    plot_combined(metrics, summary)
    plot_faceted(metrics, summary)

    manifest = {
        "analysis": "held-out recovery of reference-defined marker DEGs",
        "marker_panel": "50 unique reference-defined markers per cell type from step 20",
        "test": (
            "one-sample one-sided t-test of target-minus-rest log2(CPM+1) effects "
            "across valid donor-condition pseudobulk pairs"
        ),
        "multiple_testing": "BH correction separately within each fixed 50-marker cell-type panel",
        "discovery_rule": "BH q < 0.05 and positive mean held-out effect",
        "fdr_threshold": FDR_THRESHOLD,
        "n_depths": len(RATES),
        "n_thinning_replicates": N_REPLICATES,
        "heldout_only_testing": True,
        "reference_only_marker_selection_and_direction": True,
        "depths_match_step_20": True,
    }
    (OUTPUT / "22_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
