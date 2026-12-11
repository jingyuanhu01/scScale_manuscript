#!/usr/bin/env python3
"""Build the complete donor-lineage-stage pseudobulk count matrix once."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config) as handle:
        config = json.load(handle)

    work = Path(config["work_dir"])
    prepared = work / "work"
    prepared.mkdir(parents=True, exist_ok=True)
    for directory in [work / "results/tasks", work / "results/summary", work / "logs"]:
        directory.mkdir(parents=True, exist_ok=True)

    counts = sparse.load_npz(config["full_counts"]).tocsr()
    metadata = pd.read_csv(config["metadata"])
    genes = pd.read_csv(config["genes"])["index"].astype(str).to_numpy()
    if counts.shape != (len(metadata), len(genes)):
        raise ValueError("Counts, metadata, and genes are not aligned")

    total_by_gene = np.asarray(counts.sum(axis=0)).ravel()
    keep = total_by_gene >= int(config["min_total_gene_count"])
    counts = counts[:, keep]
    genes = genes[keep]

    keys = metadata[["Donor", "lineage", "activation_stage"]].astype(str).agg("|".join, axis=1)
    levels = pd.Index(sorted(keys.unique()))
    codes = levels.get_indexer(keys)
    membership = sparse.csr_matrix(
        (np.ones(len(codes), dtype=np.int8), (codes, np.arange(len(codes)))),
        shape=(len(levels), len(codes)),
    )
    pseudobulk = (membership @ counts).tocsr()
    n_cells = np.bincount(codes, minlength=len(levels))
    samples = pd.DataFrame(
        [value.split("|", 2) for value in levels],
        columns=["Donor", "lineage", "activation_stage"],
    )
    samples["n_cells"] = n_cells
    samples["library_size"] = np.asarray(pseudobulk.sum(axis=1)).ravel()
    retain = (samples["n_cells"] >= int(config["min_cells_per_pseudobulk"])) & (
        samples["library_size"] > 0
    )
    samples = samples.loc[retain].reset_index(drop=True)
    pseudobulk = pseudobulk[retain.to_numpy()]

    with gzip.open(prepared / "full_pseudobulk_genes_by_samples.mtx.gz", "wb") as handle:
        mmwrite(handle, pseudobulk.T.tocoo(), field="integer")
    samples.to_csv(prepared / "full_pseudobulk_samples.csv", index=False)
    pd.DataFrame({"gene": genes}).to_csv(prepared / "full_pseudobulk_genes.csv", index=False)

    audit = {
        "n_cells": int(counts.shape[0]),
        "n_genes": int(counts.shape[1]),
        "n_pseudobulks": int(pseudobulk.shape[0]),
        "median_total_umi_per_cell": float(np.median(np.asarray(sparse.load_npz(config["full_counts"]).sum(axis=1)).ravel())),
        "n_trajectories": int(config["n_trajectories"]),
        "n_thinning_depths": int(len(config["fractions"])),
    }
    (prepared / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
