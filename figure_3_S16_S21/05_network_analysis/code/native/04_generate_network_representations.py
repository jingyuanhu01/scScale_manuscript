#!/usr/bin/env python3
"""04: Generate fixed-rank signed coexpression graph representations."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.sparse.linalg import eigsh

from pipeline_config import METADATA, NETWORK_RANK, SEED, result_dir
from representation_utils import (
    load_indices,
    load_manifest,
    load_molecular_reference,
    load_query_view,
    log_normalize,
    save_representation,
)


OUTPUT = result_dir("04_network_representations")
REPRESENTATIONS = OUTPUT / "representations"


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


def graph_embedding(counts, donors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = log_normalize(counts).toarray().astype(np.float32)
    z = donor_standardize(values, donors)
    denominator = len(z) - np.unique(donors).size
    if denominator <= 0:
        raise ValueError("Not enough cells for donor-adjusted correlations")
    graph = (z.T @ z).astype(np.float64) / denominator
    graph = 0.5 * (graph + graph.T)
    np.fill_diagonal(graph, 0.0)
    if not np.isfinite(graph).all():
        raise ValueError("Coexpression graph contains non-finite values")
    v0 = np.linspace(1.0, 2.0, graph.shape[0], dtype=np.float64)
    eigenvalues, eigenvectors = eigsh(
        graph,
        k=NETWORK_RANK,
        which="LM",
        tol=1e-6,
        v0=v0,
    )
    order = np.argsort(np.abs(eigenvalues))[::-1]
    eigenvalues = eigenvalues[order]
    embedding = eigenvectors[:, order]
    embedding -= embedding.mean(axis=0, keepdims=True)
    q, _ = np.linalg.qr(embedding, mode="reduced")
    return q[:, :NETWORK_RANK].T, eigenvalues


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPRESENTATIONS.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    cells, genes = load_indices()
    cell_ids = cells["cell_id"].astype(str).to_numpy()
    gene_column = "gene" if "gene" in genes.columns else genes.columns[0]
    gene_ids = genes[gene_column].astype(str).to_numpy()
    metadata = pd.read_csv(METADATA, dtype={"cell_id": str}).set_index("cell_id")
    metadata = metadata.reindex(cell_ids)
    if metadata["Donor"].isna().any():
        raise ValueError("Donor metadata are incomplete")
    donors = metadata["Donor"].astype(str).to_numpy()

    rows = []
    jobs = [("molecular_reference", load_molecular_reference())]
    jobs.extend((str(row["view_id"]), load_query_view(row)) for _, row in manifest.iterrows())
    for view_id, counts in jobs:
        representation, eigenvalues = graph_embedding(counts, donors)
        save_representation(
            REPRESENTATIONS / f"{view_id}.csv.gz", representation, gene_ids
        )
        rows.append({
            "view_id": view_id,
            "n_genes": len(gene_ids),
            "n_cells": len(cell_ids),
            "representation_rank": NETWORK_RANK,
            "eigenvalues": ";".join(str(float(value)) for value in eigenvalues),
        })
        print(f"{view_id}: network rank={NETWORK_RANK}", flush=True)

    pd.DataFrame(rows).to_csv(OUTPUT / "04_representation_summary.csv", index=False)
    config = {
        "representation": "largest-magnitude signed donor-adjusted coexpression graph eigenspace",
        "rank": NETWORK_RANK,
        "genes": len(gene_ids),
        "normalization": "log1p CP10K",
        "donor_adjustment": "within-donor standardization before pooled cross-product",
        "diagonal": 0,
        "edge_threshold_for_information": None,
        "entity_axis": "genes",
    }
    (OUTPUT / "04_manifest.json").write_text(json.dumps(config, indent=2) + "\n")
    (OUTPUT / "_SUCCESS").write_text("validated\n")


if __name__ == "__main__":
    main()
