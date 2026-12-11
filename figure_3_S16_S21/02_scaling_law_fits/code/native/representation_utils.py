"""Shared I/O and representation utilities for the numbered pipeline."""

from __future__ import annotations

import gzip
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from sklearn.decomposition import PCA
from sklearn.neighbors import kneighbors_graph

from pipeline_config import N_NEIGHBORS, PCA_COMPONENTS, SEED, result_dir


VIEWS = result_dir("01_log_umi_views")


def load_indices() -> tuple[pd.DataFrame, pd.DataFrame]:
    cells = pd.read_csv(VIEWS / "01_cells.csv.gz", dtype={"cell_id": str})
    genes = pd.read_csv(VIEWS / "01_genes.csv.gz", dtype=str)
    return cells, genes


def load_manifest() -> pd.DataFrame:
    manifest = pd.read_csv(VIEWS / "01_view_manifest.csv")
    if manifest["view_id"].duplicated().any() or manifest["is_reference"].sum() != 1:
        raise ValueError("Invalid UMI-view manifest")
    return manifest


def read_genes_by_cells(path: Path) -> sparse.csr_matrix:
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


def pca_scores(counts: sparse.csr_matrix, seed: int = SEED) -> np.ndarray:
    values = log_normalize(counts).toarray().astype(np.float32, copy=False)
    scores = PCA(
        n_components=PCA_COMPONENTS,
        svd_solver="randomized",
        random_state=seed,
    ).fit_transform(values)
    scores -= scores.mean(axis=0, keepdims=True)
    if scores.shape != (counts.shape[0], PCA_COMPONENTS) or not np.isfinite(scores).all():
        raise ValueError("Invalid PCA scores")
    return scores.astype(np.float32)


def weighted_neighbor_graph(scores: np.ndarray) -> nx.Graph:
    distances = kneighbors_graph(
        scores,
        n_neighbors=N_NEIGHBORS,
        mode="distance",
        metric="cosine",
        include_self=False,
        n_jobs=-1,
    ).tocsr()
    positive = distances.data[distances.data > 0]
    scale = float(np.median(positive)) if positive.size else 1.0
    distances.data = np.exp(-distances.data / max(scale, 1e-12))
    weights = distances.maximum(distances.T)
    weights.setdiag(0)
    weights.eliminate_zeros()
    return nx.from_scipy_sparse_array(weights, edge_attribute="weight")


def louvain_assignments(graph: nx.Graph, resolution: float, seed: int = SEED) -> np.ndarray:
    communities = nx.community.louvain_communities(
        graph,
        weight="weight",
        resolution=resolution,
        threshold=1e-7,
        seed=seed,
    )
    assignments = np.empty(graph.number_of_nodes(), dtype=np.int32)
    for cluster, members in enumerate(communities):
        assignments[np.fromiter(members, dtype=np.int64)] = cluster
    return assignments


def centered_subspace(values: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    centered = np.asarray(values, dtype=np.float64)
    centered -= centered.mean(axis=0, keepdims=True)
    u, singular, _ = np.linalg.svd(centered, full_matrices=False)
    tolerance = max(centered.shape) * np.finfo(float).eps * singular[0]
    effective_rank = int(np.count_nonzero(singular > tolerance))
    if effective_rank < rank:
        raise ValueError(f"Representation rank {effective_rank} is below requested rank {rank}")
    return u[:, :rank], singular[:rank]


def cluster_subspace(assignments: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    labels = np.unique(assignments)
    one_hot = np.column_stack([assignments == label for label in labels]).astype(float)
    return centered_subspace(one_hot, rank)


def save_representation(path: Path, representation: np.ndarray, entity_ids: np.ndarray) -> None:
    representation = np.asarray(representation, dtype=np.float64)
    if representation.ndim != 2 or representation.shape[1] != len(entity_ids):
        raise ValueError("Representation must have dimensions in rows and entities in columns")
    if not np.isfinite(representation).all():
        raise ValueError("Representation contains non-finite values")
    frame = pd.DataFrame(representation, columns=entity_ids.astype(str))
    frame.insert(0, "dimension", [f"dimension_{index + 1}" for index in range(len(frame))])
    frame.to_csv(path, index=False, compression="gzip")
