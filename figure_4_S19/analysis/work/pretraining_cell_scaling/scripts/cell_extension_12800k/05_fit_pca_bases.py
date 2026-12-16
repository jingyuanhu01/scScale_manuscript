#!/usr/bin/env python
"""Fit and save one frozen scTab PCA basis from the 24-matrix bank."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp


ROOT = Path("@ROOT@/work/pretraining_cell_scaling")
PANEL_FILE = ROOT / "manifests" / "pca" / "sctab_hvg_2000.tsv"
OUTPUT_DIR = ROOT / "outputs" / "cell_extension_12800k" / "pca_bases"
SIZES = (2_220, 4_440, 8_880, 17_760, 35_520, 71_040, 142_080, 222_000)
RANK = 10
TARGET_SUM = 10_000.0
PCA_SEED = 20260820


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_npz(destination: Path, **arrays: np.ndarray) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, destination)


def atomic_text(destination: Path, text: str) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, destination)


def resolve(index: int) -> tuple[int, int]:
    if not 0 <= index < 42:
        raise ValueError("index must be in [0,41]")
    if index < 24:
        return index // 8, SIZES[index % 8]
    if index < 30:
        return (index - 24) // 2, (444000,888000)[(index - 24) % 2]
    if index < 33:
        return index - 30, 1600000
    if index < 36:
        return index - 33, 3200000
    if index < 39:
        return index - 36, 6400000
    return index - 39, 12800000




def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--basis-index", type=int, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    seed, n_cells = resolve(args.basis_index)
    basis_id = os.environ.get("PRETRAINING_UMI_MODEL_ID", f"sctab_seed{seed}_n{n_cells}_pca10")
    input_file = Path(os.environ.get(
        "PRETRAINING_UMI_INPUT",
        ROOT / "data" / "nested_raw" / f"seed_{seed}" / f"sctab_seed{seed}_n{n_cells}_raw.h5ad",
    ))
    output_dir = Path(os.environ.get("PRETRAINING_UMI_OUTPUT_ROOT", OUTPUT_DIR))
    basis_dir = output_dir / basis_id
    basis_file = basis_dir / "basis.npz"
    loadings_file = basis_dir / "loadings.tsv.gz"
    eigenvalues_file = basis_dir / "eigenvalues.tsv"
    metadata_file = basis_dir / "metadata.json"
    complete = basis_dir / "_SUCCESS"
    if complete.exists() and not args.overwrite:
        print(f"Reusing complete basis {basis_id}")
        return
    if not input_file.is_file() or not PANEL_FILE.is_file():
        raise FileNotFoundError("Required matrix or fixed gene panel is absent")
    basis_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_csv(PANEL_FILE, sep="\t")
    genes = panel["feature_id"].astype(str).to_numpy()
    if len(genes) != 2_000 or len(set(genes)) != len(genes):
        raise ValueError("Invalid fixed 2,000-gene panel")

    adata = ad.read_h5ad(input_file)
    if adata.n_obs != n_cells or adata.n_vars not in (2_000, 19_331) or not sp.issparse(adata.X):
        raise ValueError(f"Unexpected source matrix {adata.shape} or non-sparse X")
    if np.any(adata.X.data < 0):
        raise ValueError("Negative raw counts detected")
    missing = pd.Index(genes).difference(adata.var_names)
    if len(missing):
        raise ValueError(f"Panel genes absent from scTab matrix: {missing[:10].tolist()}")

    # Compact UMI-scaling inputs retain the whole-transcriptome library size in
    # obs while storing only the unchanged 2,000-gene panel.
    if adata.n_vars == 2_000:
        if not adata.var_names.equals(pd.Index(genes)) or "retained_total_umi" not in adata.obs:
            raise ValueError("Compact UMI input lacks the fixed panel or total-UMI denominator")
        totals = adata.obs["retained_total_umi"].to_numpy(dtype=np.float64)
        totals[totals <= 0] = 1.0
        adata.X = sp.diags(TARGET_SUM / totals) @ sp.csr_matrix(adata.X)
        adata.X.data = np.log1p(adata.X.data)
    else:
        sc.pp.normalize_total(adata, target_sum=TARGET_SUM)
        sc.pp.log1p(adata)
        adata = adata[:, genes].copy()
    gene_mean = np.asarray(adata.X.mean(axis=0)).ravel().astype(np.float64)
    sc.pp.pca(
        adata,
        n_comps=RANK,
        zero_center=True,
        svd_solver="arpack",
        random_state=PCA_SEED,
    )
    loadings = np.asarray(adata.varm["PCs"], dtype=np.float64)
    eigenvalues = np.asarray(adata.uns["pca"]["variance"], dtype=np.float64)
    ratios = np.asarray(adata.uns["pca"]["variance_ratio"], dtype=np.float64)
    scores = np.asarray(adata.obsm["X_pca"], dtype=np.float64)
    if loadings.shape != (2_000, RANK) or eigenvalues.shape != (RANK,):
        raise ValueError("Unexpected PCA basis dimensions")
    if not all(np.isfinite(x).all() for x in (gene_mean, loadings, eigenvalues, ratios, scores)):
        raise ValueError("Non-finite PCA output")
    if np.any(eigenvalues <= 0) or np.any(np.diff(eigenvalues) > 1e-8):
        raise ValueError("PCA eigenvalues are nonpositive or not descending")
    projected_mean = scores.mean(axis=0)
    if np.max(np.abs(projected_mean)) > 2e-4:
        raise ValueError(f"Training scores are not centered: {projected_mean}")

    atomic_npz(
        basis_file,
        feature_id=genes.astype("U"),
        feature_name=panel["feature_name"].astype(str).to_numpy(dtype="U"),
        gene_mean=gene_mean,
        loadings=loadings,
        eigenvalues=eigenvalues,
        explained_variance_ratio=ratios,
    )
    loading_table = pd.DataFrame(loadings, columns=[f"PC{i}" for i in range(1, RANK + 1)])
    loading_table.insert(0, "feature_name", panel["feature_name"].astype(str).to_numpy())
    loading_table.insert(0, "feature_id", genes)
    loading_table.insert(2, "training_mean", gene_mean)
    temporary_loadings = loadings_file.with_suffix(loadings_file.suffix + ".tmp")
    loading_table.to_csv(temporary_loadings, sep="\t", index=False, compression="gzip")
    os.replace(temporary_loadings, loadings_file)
    eigen_table = pd.DataFrame(
        {
            "component": np.arange(1, RANK + 1),
            "eigenvalue": eigenvalues,
            "explained_variance_ratio": ratios,
        }
    )
    temporary_eigen = eigenvalues_file.with_suffix(eigenvalues_file.suffix + ".tmp")
    eigen_table.to_csv(temporary_eigen, sep="\t", index=False)
    os.replace(temporary_eigen, eigenvalues_file)
    metadata = {
        "basis_id": basis_id,
        "basis_index": args.basis_index,
        "sampling_seed": seed,
        "n_cells": n_cells,
        "n_genes": 2_000,
        "rank": RANK,
        "input_file": str(input_file),
        "panel_file": str(PANEL_FILE),
        "normalization": "normalize_total target_sum=10000 using whole-transcriptome retained_total_umi; log1p",
        "centering": "training scTab gene means; no variance scaling",
        "solver": "Scanpy PCA with zero_center=True and ARPACK",
        "random_state": PCA_SEED,
        "basis_sha256": sha256(basis_file),
        "largest_training_score_mean_abs": float(np.max(np.abs(projected_mean))),
    }
    atomic_text(metadata_file, json.dumps(metadata, indent=2) + "\n")
    atomic_text(complete, metadata["basis_sha256"] + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
