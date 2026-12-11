#!/usr/bin/env python3
"""20: Empirical MI of reference-defined marker contrasts across RNA depth."""

from __future__ import annotations

from itertools import combinations
import json

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr, spearmanr

from pipeline_config import OUTPUTS


INPUT = OUTPUTS / "03_testing_matrix"
HVG_INPUT = OUTPUTS / "05_scscale_hvg_matrix"
RECOVERY_INPUT = OUTPUTS / "16_deg_marker_recovery"
OUTPUT = OUTPUTS / "20_deg_marker_contrast_mi"

RATES = (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30,
         0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
CELL_TYPES = ("TN", "TCM", "TEM", "TEMRA", "nTreg", "Other")
PAIRS = tuple(combinations(CELL_TYPES, 2))
N_MARKERS_PER_TYPE = 50
N_REPLICATES = 3
N_NULL_PERMUTATIONS = 100
REFERENCE_PROBABILITY = 0.5
EXPECTED_RANK = len(CELL_TYPES) - 1
MIN_CELLS_PER_ARM = 3
SEED = 20260819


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


def log2_cpm_for_cells(
    counts: sparse.csr_matrix, selected: np.ndarray, gene_indices: np.ndarray,
) -> np.ndarray:
    library = float(counts[selected].sum())
    if library <= 0:
        raise ValueError("A donor-condition-cell-type pseudobulk has no molecules")
    gene_counts = np.asarray(counts[selected][:, gene_indices].sum(axis=0)).ravel()
    return np.log2(1.0 + 1_000_000.0 * gene_counts / library)


def balanced_pairwise_contrasts(
    counts: sparse.csr_matrix,
    labels: np.ndarray,
    donors: np.ndarray,
    conditions: np.ndarray,
    gene_indices: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Gene x pair effects from six donor/condition-balanced expression profiles."""
    profiles = np.empty((len(gene_indices), len(CELL_TYPES)), dtype=float)
    support_rows: list[dict[str, object]] = []
    unique_donors = np.unique(donors)
    unique_conditions = np.unique(conditions)

    for type_index, cell_type in enumerate(CELL_TYPES):
        donor_profiles = []
        for donor in unique_donors:
            condition_profiles = []
            for condition in unique_conditions:
                selected = (
                    (donors == donor) & (conditions == condition) & (labels == cell_type)
                )
                n_cells = int(np.count_nonzero(selected))
                if n_cells < MIN_CELLS_PER_ARM:
                    continue
                condition_profiles.append(log2_cpm_for_cells(counts, selected, gene_indices))
                support_rows.append({
                    "Cell_type": cell_type,
                    "donor": donor,
                    "condition": condition,
                    "cells": n_cells,
                })
            if not condition_profiles:
                raise ValueError(f"No supported conditions for {cell_type}, donor {donor}")
            donor_profiles.append(np.mean(condition_profiles, axis=0))
        if len(donor_profiles) != 3:
            raise ValueError(f"Expression for {cell_type} does not contain all donors")
        profiles[:, type_index] = np.mean(donor_profiles, axis=0)

    effects = np.column_stack([
        profiles[:, CELL_TYPES.index(left)] - profiles[:, CELL_TYPES.index(right)]
        for left, right in PAIRS
    ])
    return effects, support_rows


def orthonormal_basis(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = np.asarray(values, dtype=np.float64)
    centered = centered - centered.mean(axis=0, keepdims=True)
    u, singular, _ = np.linalg.svd(centered, full_matrices=False)
    tolerance = max(centered.shape) * np.finfo(float).eps * singular[0]
    rank = int(np.count_nonzero(singular > tolerance))
    if rank != EXPECTED_RANK:
        raise ValueError(f"Pairwise contrast matrix has rank {rank}, expected {EXPECTED_RANK}")
    return u[:, :rank], singular[:rank]


def subspace_information(left: np.ndarray, right: np.ndarray) -> tuple[float, np.ndarray]:
    correlations = np.linalg.svd(left.T @ right, compute_uv=False)
    gamma = np.clip(correlations ** 2, 0.0, 1.0 - 1e-12)
    return float(-0.5 * np.log1p(-gamma).sum()), correlations


def select_balanced_reference_markers(reference_markers: pd.DataFrame) -> pd.DataFrame:
    gene_owner = (
        reference_markers.sort_values(
            "reference_balanced_log2cpm_difference", ascending=False
        ).drop_duplicates("gene").set_index("gene")["Cell_type"]
    )
    owned = reference_markers[
        reference_markers.apply(
            lambda row: gene_owner.loc[row["gene"]] == row["Cell_type"], axis=1
        )
    ]
    selected = pd.concat([
        owned[owned["Cell_type"] == cell_type].sort_values("rank").head(
            N_MARKERS_PER_TYPE
        )
        for cell_type in CELL_TYPES
    ], ignore_index=True)
    expected = N_MARKERS_PER_TYPE * len(CELL_TYPES)
    if len(selected) != expected or selected["gene"].nunique() != expected:
        raise ValueError("Could not construct the balanced unique reference marker panel")
    return selected


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    counts = sparse.load_npz(INPUT / "03_counts_all_genes.npz").tocsr()
    metadata = pd.read_csv(INPUT / "03_metadata.csv.gz", dtype={"cell_id": str})
    genes = pd.read_csv(INPUT / "03_genes.csv")
    hvg_table = pd.read_csv(HVG_INPUT / "05_genes.csv.gz")
    reference_markers = pd.read_csv(RECOVERY_INPUT / "16_reference_top100_markers.csv")
    depth_reference = pd.read_csv(RECOVERY_INPUT / "16_depth_summary.csv")
    if counts.shape != (len(metadata), len(genes)):
        raise ValueError("Count matrix dimensions do not match annotations")
    if list(hvg_table.columns) != ["gene"] or len(hvg_table) != 2_000:
        raise ValueError("Frozen-HVG annotation has an unexpected schema or length")

    selected = select_balanced_reference_markers(reference_markers)
    selected.to_csv(OUTPUT / "20_reference_marker_panel.csv", index=False)
    gene_lookup = pd.Series(np.arange(len(genes)), index=genes["index"].astype(str))
    marker_indices = gene_lookup.loc[selected["gene"].astype(str)].to_numpy(dtype=int)
    hvg_indices = gene_lookup.loc[hvg_table["gene"].astype(str)].to_numpy(dtype=int)
    labels = metadata["Cell_population"].astype(str).map(collapse_cell_type).to_numpy()
    donors = metadata["Donor"].astype(str).to_numpy()
    conditions = metadata["condition"].astype(str).to_numpy()

    split_rng = np.random.default_rng(SEED + 16)
    reference = counts.copy()
    reference.data = split_rng.binomial(reference.data, REFERENCE_PROBABILITY).astype(np.int32)
    reference.eliminate_zeros()
    heldout_pool = (counts - reference).tocsr()
    heldout_pool.eliminate_zeros()
    if (reference + heldout_pool != counts).nnz:
        raise ValueError("Reference and held-out molecules do not reconstruct full counts")

    reference_effects, support = balanced_pairwise_contrasts(
        reference, labels, donors, conditions, marker_indices
    )
    q_reference, reference_singular = orthonormal_basis(reference_effects)
    pd.DataFrame(support).drop_duplicates().to_csv(
        OUTPUT / "20_pairwise_stratum_support.csv", index=False
    )
    pair_names = [f"{left}_vs_{right}" for left, right in PAIRS]
    pd.DataFrame(reference_effects, columns=pair_names).assign(
        gene=selected["gene"].to_numpy(),
        marker_cell_type=selected["Cell_type"].to_numpy(),
        reference_rank=selected["rank"].to_numpy(),
    ).to_csv(OUTPUT / "20_reference_pairwise_contrasts.csv", index=False)

    point_rows = []
    canonical_rows = []
    heldout_rows = []
    for rate_index, rate in enumerate(RATES):
        for replicate in range(1, N_REPLICATES + 1):
            seed = SEED + 160_000 + 10_000 * rate_index + replicate
            heldout = thin_counts(heldout_pool, rate, seed)
            hvg_totals = np.asarray(heldout[:, hvg_indices].sum(axis=1)).ravel()
            median_hvg_umi = float(np.median(hvg_totals))
            heldout_effects, heldout_support = balanced_pairwise_contrasts(
                heldout, labels, donors, conditions, marker_indices
            )
            if pd.DataFrame(heldout_support).drop_duplicates().shape != \
                    pd.DataFrame(support).drop_duplicates().shape:
                raise ValueError("Paired cell-count support changed across thinning")
            q_heldout, heldout_singular = orthonormal_basis(heldout_effects)
            raw_information, correlations = subspace_information(q_reference, q_heldout)
            null_rng = np.random.default_rng(seed + 700_000)
            null_values = np.array([
                subspace_information(
                    q_reference, q_heldout[null_rng.permutation(len(q_heldout))]
                )[0]
                for _ in range(N_NULL_PERMUTATIONS)
            ])
            null_mean = float(np.mean(null_values))
            empirical_information = max(0.0, raw_information - null_mean)
            flat_reference = reference_effects.ravel()
            flat_heldout = heldout_effects.ravel()
            point_rows.append({
                "sampling_rate_of_heldout_pool": rate,
                "replicate": replicate,
                "seed": seed,
                "median_hvg_umi": median_hvg_umi,
                "mean_hvg_umi": float(np.mean(hvg_totals)),
                "zero_hvg_umi_cells": int(np.count_nonzero(hvg_totals == 0)),
                "n_marker_genes": len(selected),
                "n_pairwise_contrasts": len(PAIRS),
                "contrast_rank": len(correlations),
                "I_raw": raw_information,
                "I_null_mean": null_mean,
                "I_null_sd": float(np.std(null_values, ddof=1)),
                "I_empirical": empirical_information,
                "effect_pearson": float(pearsonr(flat_reference, flat_heldout).statistic),
                "effect_spearman": float(spearmanr(flat_reference, flat_heldout).statistic),
            })
            for component, correlation in enumerate(correlations, 1):
                canonical_rows.append({
                    "sampling_rate_of_heldout_pool": rate,
                    "replicate": replicate,
                    "median_hvg_umi": median_hvg_umi,
                    "component": component,
                    "canonical_correlation": float(correlation),
                    "reference_singular_value": float(reference_singular[component - 1]),
                    "heldout_singular_value": float(heldout_singular[component - 1]),
                })
            # Save replicate 1 effects so they align exactly with the heatmap series.
            if replicate == 1:
                frame = pd.DataFrame(heldout_effects, columns=pair_names)
                frame.insert(0, "reference_rank", selected["rank"].to_numpy())
                frame.insert(0, "marker_cell_type", selected["Cell_type"].to_numpy())
                frame.insert(0, "gene", selected["gene"].to_numpy())
                frame.insert(0, "median_hvg_umi", median_hvg_umi)
                frame.insert(0, "sampling_rate_of_heldout_pool", rate)
                heldout_rows.append(frame)
            print(
                f"rate={rate:g} rep={replicate} median_HVG_UMI={median_hvg_umi:g} "
                f"MI={empirical_information:.6f}", flush=True,
            )

    points = pd.DataFrame(point_rows)
    first = points[points["replicate"] == 1].sort_values("sampling_rate_of_heldout_pool")
    expected = depth_reference.sort_values("sampling_rate_of_query_pool")
    if not np.array_equal(first["median_hvg_umi"].to_numpy(), expected["median_hvg_umi"].to_numpy()):
        raise ValueError("Replicate-1 depths differ from the established DEG series")
    points.to_csv(OUTPUT / "20_deg_marker_mi_points.csv", index=False)
    pd.DataFrame(canonical_rows).to_csv(OUTPUT / "20_deg_marker_canonical_correlations.csv", index=False)
    pd.concat(heldout_rows, ignore_index=True).to_csv(
        OUTPUT / "20_heldout_pairwise_contrasts_replicate1.csv.gz", index=False
    )

    manifest = {
        "analysis": "reference-marker pairwise-contrast empirical MI",
        "marker_panel": {
            "markers_per_cell_type": N_MARKERS_PER_TYPE,
            "n_unique_markers": len(selected),
            "selection_source": "reference molecules only",
            "overlap_resolution": "strongest reference effect owns shared gene",
        },
        "matrix": {
            "observations": "300 reference-defined marker genes",
            "features": "15 signed pairwise cell-type contrasts",
            "intrinsic_rank": EXPECTED_RANK,
            "effect": (
                "cell-type log2(CPM+1) profiles with conditions averaged within donor "
                "and donors averaged equally, followed by all pairwise differences"
            ),
        },
        "molecular_split": {"reference_probability": REFERENCE_PROBABILITY, "seed": SEED + 16},
        "sampling_rates": list(RATES),
        "n_thinning_replicates": N_REPLICATES,
        "replicate_1_matches_step_16": True,
        "mi_estimator": "rank-5 subspace MI with gene-label permutation-null correction",
        "n_null_permutations": N_NULL_PERMUTATIONS,
    }
    (OUTPUT / "20_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
