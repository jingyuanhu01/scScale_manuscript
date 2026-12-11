#!/usr/bin/env python3
"""08: Assemble all distinct five-task metrics and correlate them with global RNA information."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from pipeline_config import REPRESENTATION_RESULTS, T_CELL_RESULTS, result_dir


OUTPUT = result_dir("05_all_metric_pearson")


TASK_ORDER = {
    "Clustering": 1,
    "Cell-type separation": 2,
    "DEG": 3,
    "Pseudotime": 4,
    "Coexpression network": 5,
}


def read(relative: str) -> pd.DataFrame:
    return pd.read_csv(T_CELL_RESULTS / relative)


def add_card(
    cards: list[dict[str, object]],
    series_store: list[pd.DataFrame],
    task: str,
    abbreviation: str,
    full_name: str,
    depth: pd.DataFrame,
    source_file: str,
    depth_design: str,
    lower_is_better: bool = False,
) -> None:
    required = {"depth", "umi_level", "global_rna_information", "metric_value"}
    if not required.issubset(depth.columns):
        raise ValueError(f"{abbreviation} lacks {required - set(depth.columns)}")
    depth = depth[["depth", "umi_level", "global_rna_information", "metric_value"]].dropna().sort_values("depth").copy()
    if depth["depth"].duplicated().any() or len(depth) < 8:
        raise ValueError(f"{abbreviation} has invalid depth grain: n={len(depth)}")
    oriented = -depth["metric_value"] if lower_is_better else depth["metric_value"]
    result = pearsonr(depth["global_rna_information"], oriented)
    card_order = 1 + sum(row["task"] == task for row in cards)
    metric_id = f"{TASK_ORDER[task]:02d}_{card_order:02d}"
    cards.append({
        "task_order": TASK_ORDER[task],
        "task": task,
        "card_order": card_order,
        "metric_id": metric_id,
        "metric_abbreviation": abbreviation,
        "metric_full_name": full_name,
        "pearson_r": float(result.statistic),
        "pearson_p_value": float(result.pvalue),
        "n_depths": len(depth),
        "depth_design": depth_design,
        "lower_is_better": lower_is_better,
        "orientation_for_correlation": "negated" if lower_is_better else "as observed",
        "source_file": source_file,
        "anchor": "global RNA information from the matching depth design",
    })
    series = depth.copy()
    series["metric_value_oriented"] = oriented.to_numpy()
    series.insert(0, "metric_id", metric_id)
    series.insert(1, "task", task)
    series.insert(2, "metric_abbreviation", abbreviation)
    series_store.append(series)


def current_depth(metric_frame: pd.DataFrame, metric_column: str) -> pd.DataFrame:
    global_points = pd.read_csv(
        result_dir("01_global_rna_information") / "01_global_rna_information_points.csv"
    )[["view_id", "depth_index", "U", "I_empirical"]].rename(
        columns={"I_empirical": "global_rna_information"}
    )
    merged = global_points.merge(
        metric_frame[["view_id", metric_column]], on="view_id", validate="one_to_one"
    )
    return merged.groupby("depth_index", as_index=False).agg({
        "global_rna_information": "mean",
        "U": "mean",
        metric_column: "mean",
    }).rename(columns={"depth_index": "depth", "U": "umi_level", metric_column: "metric_value"})


def preliminary_global() -> pd.DataFrame:
    points = read("07_umi_anchored_effective_fit/07_empirical_umi_points.csv")
    return points.groupby("sampling_rate_of_query_pool", as_index=False).agg({
        "I_empirical": "mean",
        "U": "mean",
    }).rename(
        columns={
            "sampling_rate_of_query_pool": "depth",
            "I_empirical": "global_rna_information",
            "U": "umi_level",
        }
    )


def preliminary_depth(metric_frame: pd.DataFrame, metric_column: str, rate_column: str) -> pd.DataFrame:
    metric = metric_frame.groupby(rate_column, as_index=False)[metric_column].mean().rename(
        columns={rate_column: "depth", metric_column: "metric_value"}
    )
    return preliminary_global().merge(metric, on="depth", validate="one_to_one")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cards: list[dict[str, object]] = []
    series_store: list[pd.DataFrame] = []

    # 1. Clustering: new representation design plus all distinct preliminary endpoints.
    native = pd.read_csv(
        REPRESENTATION_RESULTS / "05_representation_information_scaling/05_all_representation_mi_points.csv"
    )
    cluster_native = native.loc[native["task"] == "clustering", ["view_id", "I_empirical"]]
    cluster_current = pd.read_csv(result_dir("02_clustering_metrics") / "02_clustering_metrics.csv")
    current_cluster_specs = [
        (cluster_native, "I_empirical", "RepMI", "Clustering representation information"),
        (cluster_current, "adjusted_rand_index", "ARI", "Adjusted Rand index to molecular-reference clusters"),
        (cluster_current, "normalized_mutual_information", "K5-NMI", "Fixed-K normalized mutual information"),
        (cluster_current, "cell_type_cluster_purity", "CT purity", "Cell-type cluster purity"),
    ]
    for frame, column, short, full in current_cluster_specs:
        add_card(cards, series_store, "Clustering", short, full, current_depth(frame, column),
                 str(Path(frame.attrs.get("source", "current exact-view pipeline"))), "current 12-depth")
    label_mi = read("09_cell_type_umi_scaling/09_cell_type_mi_points.csv")
    add_card(cards, series_store, "Clustering", "Label MI", "Direct cell-type label information",
             preliminary_depth(label_mi, "I_empirical", "sampling_rate_of_query_pool"),
             "09_cell_type_umi_scaling/09_cell_type_mi_points.csv", "preliminary 14-depth")
    old_cluster = read("10_clustering_metrics/10_clustering_metrics_long.csv")
    for key, short, full in [
        ("normalized_mutual_information", "Louvain NMI", "Louvain cluster normalized mutual information"),
        ("neighborhood_purity", "kNN purity", "30-nearest-neighbor cell-type purity"),
        ("knn_balanced_accuracy", "kNN BAcc", "30-nearest-neighbor balanced accuracy"),
    ]:
        subset = old_cluster.loc[old_cluster["metric"] == key]
        add_card(cards, series_store, "Clustering", short, full,
                 preliminary_depth(subset, "value", "sampling_rate_of_query_pool"),
                 "10_clustering_metrics/10_clustering_metrics_long.csv", "preliminary 14-depth")

    # 2. Cell-type separation: every endpoint for two fully evaluated pairs and
    # AUROC for the two additional screened pairs.
    separation_files = [
        ("TCM–TEMRA", "12_tcm_temra_mi_scaling/12_tcm_temra_mi_points.csv"),
        ("TCM–TEM", "15_tcm_tem_mi_scaling/15_tcm_tem_mi_points.csv"),
    ]
    for pair, relative in separation_files:
        frame = read(relative)
        for column, short, full in [
            ("I_empirical", f"{pair} MI", f"{pair} label information"),
            ("roc_auc", f"{pair} AUC", f"{pair} area under the ROC curve"),
            ("average_precision", f"{pair} AP", f"{pair} average precision"),
            ("balanced_accuracy", f"{pair} BAcc", f"{pair} balanced accuracy"),
            ("score_separation", f"{pair} Sep", f"{pair} standardized score separation"),
        ]:
            add_card(cards, series_store, "Cell-type separation", short, full,
                     preliminary_depth(frame, column, "sampling_rate_of_query_pool"),
                     relative, "preliminary 14-depth")
    candidates = read("13_candidate_1d_separations/13_candidate_pair_metrics.csv")
    for pair in ["TN–TCM", "TEM–TEMRA"]:
        subset = candidates.loc[candidates["pair"] == pair]
        add_card(cards, series_store, "Cell-type separation", f"{pair} AUC", f"{pair} area under the ROC curve",
                 preliminary_depth(subset, "roc_auc", "sampling_rate_of_query_pool"),
                 "13_candidate_1d_separations/13_candidate_pair_metrics.csv", "preliminary 14-depth")

    # 3. DEG: marker-contrast information, effect recovery, marker recovery,
    # and both discovery-count analyses. Cell types are averaged within depth.
    deg_points = read("21_deg_marker_mi_scaling/21_deg_marker_mi_points.csv")
    for column, short, full in [
        ("I_empirical", "Marker MI", "Marker-contrast representation information"),
        ("effect_pearson", "PairEff r", "Pairwise marker-effect Pearson correlation"),
        ("effect_spearman", "PairEff ρ", "Pairwise marker-effect Spearman correlation"),
    ]:
        add_card(cards, series_store, "DEG", short, full,
                 preliminary_depth(deg_points, column, "sampling_rate_of_heldout_pool"),
                 "21_deg_marker_mi_scaling/21_deg_marker_mi_points.csv", "preliminary 14-depth")
    marker = read("16_deg_marker_recovery/16_marker_recovery_metrics.csv")
    marker = marker.loc[marker["publication_eligible"].astype(bool)]
    for column, short, full in [
        ("marker_average_precision", "Marker AP", "Reference-marker average precision"),
        ("reference_marker_direction_agreement", "Dir agr.", "Reference-marker direction agreement"),
        ("top50_recall", "Top50 rec.", "Top-50 marker recall"),
        ("top100_recall", "Top100 rec.", "Top-100 marker recall"),
        ("effect_pearson", "OvR Eff r", "One-versus-rest effect Pearson correlation"),
        ("effect_spearman", "OvR Eff ρ", "One-versus-rest effect Spearman correlation"),
        ("n_positive_query_effect_genes", "Pos. genes", "Number of positive query-effect genes"),
    ]:
        add_card(cards, series_store, "DEG", short, full,
                 preliminary_depth(marker, column, "sampling_rate_of_query_pool"),
                 "16_deg_marker_recovery/16_marker_recovery_metrics.csv", "preliminary 14-depth")
    for relative, short, full in [
        ("22_deg_discovery_curves/22_deg_discovery_summary.csv", "Wilcox nDEG", "Mean detected DEGs by Wilcoxon analysis"),
        ("23_edger_deg_discovery_curves/23_edger_deg_discovery_summary.csv", "edgeR nDEG", "Mean detected DEGs by edgeR"),
    ]:
        frame = read(relative)
        add_card(cards, series_store, "DEG", short, full,
                 preliminary_depth(frame, "mean_detected", "sampling_rate_of_heldout_pool"),
                 relative, "preliminary 14-depth")

    # 4. Pseudotime: new independent DPT representation plus every published-
    # pseudotime prediction endpoint.
    pseudo_native = native.loc[native["task"] == "pseudotime", ["view_id", "I_empirical"]]
    pseudo_current = pd.read_csv(result_dir("03_pseudotime_metrics") / "03_pseudotime_metrics.csv")
    for frame, column, short, full, lower in [
        (pseudo_native, "I_empirical", "DPT RepMI", "DPT representation information", False),
        (pseudo_current, "pseudotime_spearman", "DPT ρ", "DPT Spearman correlation", False),
        (pseudo_current, "pseudotime_concordance_index", "DPT C-index", "DPT concordance index", False),
        (pseudo_current, "pseudotime_normalized_rmse", "−DPT NRMSE", "Negative DPT normalized RMSE", True),
    ]:
        add_card(cards, series_store, "Pseudotime", short, full, current_depth(frame, column),
                 "current exact-view pipeline", "current 12-depth", lower)
    published_mi = read("25_published_pseudotime_mi_scaling/25_published_pseudotime_mi_points.csv")
    add_card(cards, series_store, "Pseudotime", "PubPT MI", "Published-pseudotime spline information",
             preliminary_depth(published_mi, "I_empirical", "sampling_rate_of_query_pool"),
             "25_published_pseudotime_mi_scaling/25_published_pseudotime_mi_points.csv", "preliminary 14-depth")
    published_metrics = read("26_pseudotime_native_metrics/26_pseudotime_metrics_aggregate.csv")
    for column, short, full, lower in [
        ("spearman_rho", "PubPT ρ", "Published-pseudotime Spearman correlation", False),
        ("kendall_tau_b", "PubPT τ", "Published-pseudotime Kendall tau-b", False),
        ("concordance_index", "PubPT C-index", "Published-pseudotime concordance index", False),
        ("rmse", "−PubPT RMSE", "Negative published-pseudotime RMSE", True),
        ("normalized_rmse", "−PubPT NRMSE", "Negative published-pseudotime normalized RMSE", True),
        ("r_squared", "PubPT R²", "Published-pseudotime coefficient of determination", False),
    ]:
        add_card(cards, series_store, "Pseudotime", short, full,
                 preliminary_depth(published_metrics, column, "sampling_rate_of_query_pool"),
                 "26_pseudotime_native_metrics/26_pseudotime_metrics_aggregate.csv", "preliminary 14-depth", lower)

    # 5. Network: new graph representation endpoints plus every distinct
    # preliminary spectral and WGCNA preservation endpoint.
    network_native = native.loc[native["task"] == "network", ["view_id", "I_empirical"]]
    network_current = pd.read_csv(result_dir("04_network_metrics") / "04_network_metrics.csv")
    for frame, column, short, full in [
        (network_native, "I_empirical", "Net RepMI", "Coexpression-network representation information"),
        (network_current, "all_edge_spearman", "All-edge ρ", "All-edge Spearman correlation"),
        (network_current, "reference_top_edge_spearman", "Top-edge ρ", "Reference-top-edge Spearman correlation"),
        (network_current, "top_edge_overlap_fraction", "Top-edge ovl.", "Top-10,000 edge overlap"),
    ]:
        add_card(cards, series_store, "Coexpression network", short, full, current_depth(frame, column),
                 "current exact-view pipeline", "current 12-depth")
    graph = read("28_graph_spectral_mi_scaling/28_graph_spectral_mi_points.csv")
    for column, short, full in [
        ("I_empirical", "Spec MI", "Graph-spectral information"),
        ("all_edge_spearman", "Spec all-edge ρ", "Spectral-analysis all-edge Spearman correlation"),
        ("reference_top_edge_spearman", "Spec top-edge ρ", "Spectral-analysis reference-top-edge Spearman correlation"),
        ("top_edge_overlap_fraction", "Spec top ovl.", "Spectral-analysis top-edge overlap"),
    ]:
        add_card(cards, series_store, "Coexpression network", short, full,
                 preliminary_depth(graph, column, "sampling_rate_of_query_pool"),
                 "28_graph_spectral_mi_scaling/28_graph_spectral_mi_points.csv", "preliminary 14-depth")
    wgcna = read("30_wgcna_network_preservation/30_network_preservation_summary.csv")
    for key, short, full in [
        ("median_kWithin_correlation", "kWithin r", "Median intramodular-connectivity correlation"),
        ("median_Zsummary", "Zsummary", "Median WGCNA module-preservation Zsummary"),
        ("top_edge_overlap", "WGCNA top ovl.", "WGCNA top-10,000 edge recovery"),
    ]:
        subset = wgcna.loc[wgcna["metric"] == key]
        add_card(cards, series_store, "Coexpression network", short, full,
                 preliminary_depth(subset, "value", "sampling_rate_of_query_pool"),
                 "30_wgcna_network_preservation/30_network_preservation_summary.csv", "preliminary 14-depth")
    modules = read("30_wgcna_network_preservation/30_module_preservation_by_depth.csv")
    for column, short, full in [
        ("Zdensity", "Zdensity", "Median WGCNA module-preservation density Z-score"),
        ("Zconnectivity", "Zconnect.", "Median WGCNA module-preservation connectivity Z-score"),
    ]:
        add_card(cards, series_store, "Coexpression network", short, full,
                 preliminary_depth(modules, column, "sampling_rate_of_query_pool"),
                 "30_wgcna_network_preservation/30_module_preservation_by_depth.csv", "preliminary 14-depth")

    card_frame = pd.DataFrame(cards).sort_values(["task_order", "card_order"])
    series_frame = pd.concat(series_store, ignore_index=True)
    if card_frame["metric_id"].duplicated().any() or card_frame["task"].nunique() != 5:
        raise ValueError("Invalid five-task Pearson card inventory")
    if not np.isfinite(card_frame["pearson_r"]).all() or not card_frame["pearson_r"].between(-1, 1).all():
        raise ValueError("Non-finite or out-of-range Pearson correlation")
    card_frame.to_csv(OUTPUT / "05_all_metric_pearson_cards.csv", index=False)
    series_frame.to_csv(OUTPUT / "05_all_metric_depth_series.csv.gz", index=False)
    (OUTPUT / "05_metric_inventory.json").write_text(json.dumps({
        "tasks": TASK_ORDER,
        "cards_by_task": card_frame.groupby("task").size().to_dict(),
        "correlation": "Pearson correlation across empirical depth means",
        "lower_is_better_handling": "metric negated before correlation and explicitly abbreviated with a leading minus sign",
        "current_design": "12 depths; three UMI-thinning replicates averaged except the full-depth anchor",
        "preliminary_design": "14 sampling rates; three UMI-thinning replicates averaged when available",
        "fitted_curves_used": False,
        "scope": "all distinct analytical endpoints; donor/cell-type/module strata and technical diagnostics are not separate cards",
    }, indent=2) + "\n")
    (OUTPUT / "_SUCCESS").write_text("validated\n")
    print(card_frame[["task", "metric_abbreviation", "pearson_r", "n_depths", "depth_design"]].to_string(index=False))


if __name__ == "__main__":
    main()
