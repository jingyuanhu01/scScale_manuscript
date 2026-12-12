#!/usr/bin/env python3
"""04: Compare donor-adjusted coexpression graphs at every RNA depth."""

from __future__ import annotations

import json
import gzip

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from scipy.stats import rankdata

from pipeline_config import (
    METADATA,
    N_TOP_NETWORK_EDGES,
    REPRESENTATION_RESULTS,
    result_dir,
)


OUTPUT = result_dir("04_network_metrics")
VIEWS = REPRESENTATION_RESULTS / "01_log_umi_views"


def load_indices() -> tuple[pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_csv(VIEWS / "01_cells.csv.gz", dtype={"cell_id": str}),
        pd.read_csv(VIEWS / "01_genes.csv.gz", dtype=str),
    )


def load_manifest() -> pd.DataFrame:
    return pd.read_csv(VIEWS / "01_view_manifest.csv")


def read_genes_by_cells(path) -> sparse.csr_matrix:
    with gzip.open(path, "rb") as handle:
        return mmread(handle).tocsr().astype(np.int32)


def load_query_view(row: pd.Series) -> sparse.csr_matrix:
    return read_genes_by_cells(VIEWS / str(row["matrix_path"])).T.tocsr()


def load_molecular_reference() -> sparse.csr_matrix:
    return read_genes_by_cells(
        VIEWS / "01_fixed_molecular_reference_genes_by_cells.mtx.gz"
    ).T.tocsr()


def log_normalize(counts: sparse.csr_matrix) -> sparse.csr_matrix:
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    scale = np.zeros_like(totals)
    positive = totals > 0
    scale[positive] = 10_000.0 / totals[positive]
    normalized = sparse.diags(scale) @ counts.astype(np.float32)
    normalized.data = np.log1p(normalized.data)
    return normalized.tocsr()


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


def graph_edges(counts, donors: np.ndarray, upper: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    values = log_normalize(counts).toarray().astype(np.float32)
    z = donor_standardize(values, donors)
    denominator = len(z) - np.unique(donors).size
    graph = (z.T @ z).astype(np.float64) / denominator
    graph = 0.5 * (graph + graph.T)
    np.fill_diagonal(graph, 0.0)
    return graph[upper]


def rank_correlation(left_ranks: np.ndarray, right_values: np.ndarray) -> float:
    right_ranks = rankdata(right_values, method="average")
    return float(np.corrcoef(left_ranks, right_ranks)[0, 1])


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    cells, genes = load_indices()
    metadata = pd.read_csv(METADATA, dtype={"cell_id": str}).set_index("cell_id")
    metadata = metadata.reindex(cells["cell_id"].astype(str))
    donors = metadata["Donor"].astype(str).to_numpy()
    n_genes = len(genes)
    upper = np.triu_indices(n_genes, k=1)
    reference_edges = graph_edges(load_molecular_reference(), donors, upper)
    reference_ranks = rankdata(reference_edges, method="average")
    top_reference = np.argpartition(
        np.abs(reference_edges), -N_TOP_NETWORK_EDGES
    )[-N_TOP_NETWORK_EDGES:]
    top_reference_ranks = rankdata(reference_edges[top_reference], method="average")
    top_reference_set = set(top_reference.tolist())

    rows = []
    for _, view in manifest.iterrows():
        view_id = str(view["view_id"])
        query_edges = graph_edges(load_query_view(view), donors, upper)
        top_query = np.argpartition(
            np.abs(query_edges), -N_TOP_NETWORK_EDGES
        )[-N_TOP_NETWORK_EDGES:]
        rows.append({
            **view.to_dict(),
            "all_edge_spearman": rank_correlation(reference_ranks, query_edges),
            "reference_top_edge_spearman": rank_correlation(
                top_reference_ranks, query_edges[top_reference]
            ),
            "top_edge_overlap_fraction": len(top_reference_set.intersection(top_query.tolist())) / N_TOP_NETWORK_EDGES,
        })
        print(
            f"04 {view_id}: all-edge rho={rows[-1]['all_edge_spearman']:.4f} "
            f"top overlap={rows[-1]['top_edge_overlap_fraction']:.4f}",
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUTPUT / "04_network_metrics.csv", index=False)
    (OUTPUT / "04_manifest.json").write_text(json.dumps({
        "reference": "signed donor-adjusted molecular-reference coexpression graph",
        "graph": "Pearson correlations after within-donor standardization of log1p CP10K expression; diagonal removed",
        "top_edges": N_TOP_NETWORK_EDGES,
        "metrics": {
            "all_edge_spearman": "Spearman correlation over all gene pairs",
            "reference_top_edge_spearman": "Spearman correlation on reference top-|correlation| edges",
            "top_edge_overlap_fraction": "fractional overlap of reference/query top-|correlation| edges",
        },
    }, indent=2) + "\n")
    (OUTPUT / "_SUCCESS").write_text("validated\n")


if __name__ == "__main__":
    main()
