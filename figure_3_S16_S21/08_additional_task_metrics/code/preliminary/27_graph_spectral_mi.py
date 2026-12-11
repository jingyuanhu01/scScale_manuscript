#!/usr/bin/env python3
"""27: Native graph-spectral mutual information across RNA depth."""

from __future__ import annotations

import gzip
import json

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from scipy.sparse.linalg import eigsh
from scipy.stats import spearmanr

from pipeline_config import OUTPUTS


INPUT = OUTPUTS / "05_scscale_hvg_matrix"
METADATA = OUTPUTS / "03_testing_matrix" / "03_metadata.csv.gz"
DEPTH_REFERENCE = OUTPUTS / "06_empirical_umi_points" / "06_empirical_umi_points.csv"
OUTPUT = OUTPUTS / "27_graph_spectral_mi"

RATES = (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30,
         0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
REFERENCE_PROBABILITY = 0.5
N_REPLICATES = 3
GRAPH_RANK = 8
N_THETA_SPLITS = 5
N_NULL_PERMUTATIONS = 100
N_TOP_EDGES = 10_000
SEED = 20260819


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


def donor_standardize(values: np.ndarray, donors: np.ndarray) -> np.ndarray:
    standardized = np.zeros_like(values, dtype=np.float32)
    for donor in np.unique(donors):
        use = donors == donor
        block = values[use]
        mean = block.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = block.std(axis=0, ddof=1, dtype=np.float64).astype(np.float32)
        scale[~np.isfinite(scale) | (scale <= 0)] = 1.0
        standardized[use] = np.clip((block - mean) / scale, -10.0, 10.0)
    return standardized


def coexpression_graph(values: np.ndarray, donors: np.ndarray) -> np.ndarray:
    z = donor_standardize(values, donors)
    denominator = values.shape[0] - np.unique(donors).size
    if denominator <= 0:
        raise ValueError("Not enough cells to construct donor-adjusted correlations")
    graph = (z.T @ z).astype(np.float64) / denominator
    graph = 0.5 * (graph + graph.T)
    np.fill_diagonal(graph, 0.0)
    if not np.isfinite(graph).all():
        raise ValueError("Coexpression graph contains non-finite weights")
    return graph


def centered_basis(values: np.ndarray, rank: int) -> np.ndarray:
    centered = np.asarray(values, dtype=np.float64)
    centered -= centered.mean(axis=0, keepdims=True)
    u, singular, _ = np.linalg.svd(centered, full_matrices=False)
    tolerance = max(centered.shape) * np.finfo(float).eps * singular[0]
    effective_rank = int(np.count_nonzero(singular > tolerance))
    if effective_rank < rank:
        raise ValueError(f"Graph embedding rank {effective_rank} is below {rank}")
    return u[:, :rank]


def graph_embedding(graph: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    # Pin ARPACK's starting vector so identical graphs yield identical bases
    # across runs and across the three full-depth replicate labels.
    v0 = np.linspace(1.0, 2.0, graph.shape[0], dtype=np.float64)
    eigenvalues, eigenvectors = eigsh(
        graph, k=rank, which="LA", tol=1e-6, v0=v0
    )
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    return centered_basis(eigenvectors, rank), eigenvalues


def subspace_information(left: np.ndarray, right: np.ndarray) -> tuple[float, np.ndarray]:
    correlations = np.linalg.svd(left.T @ right, compute_uv=False)
    gamma = np.clip(correlations ** 2, 0.0, 1.0 - 1e-12)
    return float(-0.5 * np.log1p(-gamma).sum()), correlations


def balanced_split(metadata: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    side = np.full(len(metadata), -1, dtype=np.int8)
    grouping = metadata[["Donor", "Time_point", "collapsed_cell_type"]].astype(str)
    keys = grouping.agg("|".join, axis=1).to_numpy()
    for key in np.unique(keys):
        indices = np.flatnonzero(keys == key)
        indices = rng.permutation(indices)
        side[indices[::2]] = 0
        side[indices[1::2]] = 1
    if np.any(side < 0) or abs(np.count_nonzero(side == 0) - np.count_nonzero(side == 1)) > len(np.unique(keys)):
        raise RuntimeError("Balanced graph reliability split failed")
    return side == 0, side == 1


def estimate_target_theta(
    reference_values: np.ndarray, metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, float]:
    rows = []
    for split in range(1, N_THETA_SPLITS + 1):
        left, right = balanced_split(metadata, SEED + 700_000 + split)
        q_left, eigen_left = graph_embedding(
            coexpression_graph(reference_values[left], metadata.loc[left, "Donor"].to_numpy()),
            GRAPH_RANK,
        )
        q_right, eigen_right = graph_embedding(
            coexpression_graph(reference_values[right], metadata.loc[right, "Donor"].to_numpy()),
            GRAPH_RANK,
        )
        correlations = np.linalg.svd(q_left.T @ q_right, compute_uv=False)
        for component, correlation in enumerate(correlations, 1):
            rows.append({
                "split": split,
                "component": component,
                "split_half_canonical_correlation": float(correlation),
                "left_eigenvalue": float(eigen_left[component - 1]),
                "right_eigenvalue": float(eigen_right[component - 1]),
                "n_left_cells": int(np.count_nonzero(left)),
                "n_right_cells": int(np.count_nonzero(right)),
            })
    audit = pd.DataFrame(rows)
    component = audit.groupby("component", as_index=False).agg(
        split_half_correlation_median=("split_half_canonical_correlation", "median"),
        split_half_correlation_min=("split_half_canonical_correlation", "min"),
        split_half_correlation_max=("split_half_canonical_correlation", "max"),
    )
    # A split graph uses half the cells. Under the symmetric independent-error
    # model, its canonical correlation estimates half-sample reliability; the
    # Spearman-Brown formula estimates reliability of the full reference graph.
    r_half = component["split_half_correlation_median"].to_numpy()
    theta_full = np.clip(2.0 * r_half / (1.0 + r_half), 1e-8, 1.0 - 1e-8)
    component["theta_Y_component_full_reference"] = theta_full
    # Information-equivalent scalar: a rank-r target with this common theta has
    # the same perfect-source Gaussian MI ceiling as the component-wise target.
    theta_effective = float(1.0 - np.exp(np.mean(np.log1p(-theta_full))))
    component["theta_Y_effective"] = theta_effective
    return audit.merge(component, on="component", validate="many_to_one"), theta_effective


def edge_metrics(reference_graph: np.ndarray, query_graph: np.ndarray) -> tuple[float, float, float]:
    upper = np.triu_indices_from(reference_graph, k=1)
    reference_edges = reference_graph[upper]
    query_edges = query_graph[upper]
    edge_spearman = float(spearmanr(reference_edges, query_edges).statistic)
    top_reference = np.argpartition(np.abs(reference_edges), -N_TOP_EDGES)[-N_TOP_EDGES:]
    top_query = np.argpartition(np.abs(query_edges), -N_TOP_EDGES)[-N_TOP_EDGES:]
    overlap = float(np.intersect1d(top_reference, top_query, assume_unique=False).size / N_TOP_EDGES)
    top_edge_spearman = float(spearmanr(
        reference_edges[top_reference], query_edges[top_reference]
    ).statistic)
    return edge_spearman, top_edge_spearman, overlap


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(INPUT / "05_counts_2000_hvg_genes_by_cells.mtx.gz", "rb") as handle:
        counts = mmread(handle).tocsr().T.astype(np.int32)
    cells = pd.read_csv(INPUT / "05_cells.csv.gz", dtype={"cell_id": str})["cell_id"]
    genes = pd.read_csv(INPUT / "05_genes.csv.gz", dtype=str)
    metadata = pd.read_csv(METADATA, dtype={"cell_id": str}).set_index("cell_id").reindex(cells)
    if counts.shape != (5_868, 2_000) or len(genes) != counts.shape[1]:
        raise ValueError(f"Unexpected count or gene shape: {counts.shape}, {len(genes)}")
    if metadata[["Donor", "Time_point", "Cell_population"]].isna().any().any():
        raise ValueError("Graph balancing metadata is incomplete")
    metadata = metadata.reset_index()
    metadata["collapsed_cell_type"] = metadata["Cell_population"].astype(str).map(collapsed_cell_type)
    donors = metadata["Donor"].astype(str).to_numpy()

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

    reference_values = log_normalize_dense(reference)
    reference_graph = coexpression_graph(reference_values, donors)
    q_reference, reference_eigenvalues = graph_embedding(reference_graph, GRAPH_RANK)
    theta_audit, theta_effective = estimate_target_theta(reference_values, metadata)
    theta_audit.to_csv(OUTPUT / "27_graph_theta_Y_split_half_audit.csv", index=False)
    pd.DataFrame({
        "component": np.arange(1, GRAPH_RANK + 1),
        "reference_graph_eigenvalue": reference_eigenvalues,
    }).to_csv(OUTPUT / "27_reference_graph_eigenvalues.csv", index=False)
    gene_name_column = "gene_name" if "gene_name" in genes.columns else genes.columns[-1]
    embedding = pd.DataFrame({"gene": genes[gene_name_column].astype(str)})
    for component in range(GRAPH_RANK):
        embedding[f"graph_component_{component + 1}"] = q_reference[:, component]
    embedding.to_csv(OUTPUT / "27_reference_graph_embedding.csv.gz", index=False)

    upper = np.triu_indices_from(reference_graph, k=1)
    reference_edges = reference_graph[upper]
    top_indices = np.argpartition(np.abs(reference_edges), -N_TOP_EDGES)[-N_TOP_EDGES:]
    top_indices = top_indices[np.argsort(np.abs(reference_edges[top_indices]))[::-1]]
    pd.DataFrame({
        "gene_1": genes.iloc[upper[0][top_indices]][gene_name_column].astype(str).to_numpy(),
        "gene_2": genes.iloc[upper[1][top_indices]][gene_name_column].astype(str).to_numpy(),
        "reference_edge_weight": reference_edges[top_indices],
        "absolute_rank": np.arange(1, N_TOP_EDGES + 1),
    }).to_csv(OUTPUT / "27_reference_top_edges.csv.gz", index=False)

    established = pd.read_csv(DEPTH_REFERENCE)
    point_rows = []
    canonical_rows = []
    eigen_rows = []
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
            query_graph = coexpression_graph(log_normalize_dense(query), donors)
            q_query, query_eigenvalues = graph_embedding(query_graph, GRAPH_RANK)
            raw_information, correlations = subspace_information(q_reference, q_query)
            # Reuse one fixed bank of gene permutations at every point. This
            # makes the null subtraction paired across depths and guarantees
            # identical full-depth inputs have identical empirical MI.
            null_rng = np.random.default_rng(SEED + 1_100_000)
            null = np.array([
                subspace_information(q_reference, q_query[null_rng.permutation(len(q_query))])[0]
                for _ in range(N_NULL_PERMUTATIONS)
            ])
            null_mean = float(np.mean(null))
            empirical = max(0.0, raw_information - null_mean)
            edge_spearman, top_edge_spearman, top_edge_overlap = edge_metrics(
                reference_graph, query_graph
            )
            point_rows.append({
                "sampling_rate_of_query_pool": rate,
                "replicate": replicate,
                "seed": seed,
                "median_hvg_umi": median_umi,
                "mean_hvg_umi": float(np.mean(totals)),
                "zero_hvg_umi_cells": int(np.count_nonzero(totals == 0)),
                "graph_rank": GRAPH_RANK,
                "n_graph_genes": int(counts.shape[1]),
                "theta_Y_effective_fixed": theta_effective,
                "I_raw": raw_information,
                "I_null_mean": null_mean,
                "I_null_sd": float(np.std(null, ddof=1)),
                "I_empirical": empirical,
                "all_edge_spearman": edge_spearman,
                "reference_top_edge_spearman": top_edge_spearman,
                "top_edge_overlap_fraction": top_edge_overlap,
            })
            for component, (correlation, eigenvalue) in enumerate(
                zip(correlations, query_eigenvalues), 1
            ):
                canonical_rows.append({
                    "sampling_rate_of_query_pool": rate,
                    "replicate": replicate,
                    "median_hvg_umi": median_umi,
                    "component": component,
                    "canonical_correlation": float(correlation),
                })
                eigen_rows.append({
                    "sampling_rate_of_query_pool": rate,
                    "replicate": replicate,
                    "median_hvg_umi": median_umi,
                    "component": component,
                    "query_graph_eigenvalue": float(eigenvalue),
                })
            print(
                f"rate={rate:g} rep={replicate} U={median_umi:g} "
                f"I_graph={empirical:.6f} edge_rho={edge_spearman:.4f} "
                f"top_overlap={top_edge_overlap:.4f}", flush=True,
            )

    points = pd.DataFrame(point_rows)
    points.to_csv(OUTPUT / "27_graph_spectral_mi_points.csv", index=False)
    pd.DataFrame(canonical_rows).to_csv(
        OUTPUT / "27_graph_canonical_correlations.csv", index=False
    )
    pd.DataFrame(eigen_rows).to_csv(OUTPUT / "27_query_graph_eigenvalues.csv", index=False)
    config = {
        "analysis": "native gene-gene coexpression graph information across RNA depth",
        "graph": "donor-standardized signed Pearson coexpression; diagonal removed",
        "network_genes": "all fixed 2000 HVGs from step 05",
        "graph_target": "rank-8 centered leading-eigenvector basis of the reference graph",
        "theta_Y_estimation": {
            "n_balanced_cell_splits": N_THETA_SPLITS,
            "balancing": "donor x time point x collapsed cell type",
            "half_sample_reliability": "canonical correlations between graph eigenspaces",
            "full_reference_correction": "Spearman-Brown 2r/(1+r)",
            "scalar_compression": "information-equivalent 1-exp(mean(log(1-theta_k)))",
            "theta_Y_effective": theta_effective,
        },
        "rates": list(RATES), "n_replicates": N_REPLICATES,
        "reference_probability": REFERENCE_PROBABILITY,
        "n_null_gene_permutations": N_NULL_PERMUTATIONS,
        "disjoint_molecular_views": True,
        "seed": SEED,
    }
    (OUTPUT / "27_config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
