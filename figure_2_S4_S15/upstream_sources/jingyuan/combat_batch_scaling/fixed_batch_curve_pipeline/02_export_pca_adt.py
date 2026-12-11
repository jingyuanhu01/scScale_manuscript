#!/usr/bin/env python3
"""Compute PCA for one fixed-B matrix and export PCA/ADT arrays for scScale."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc


ROOT = Path(os.environ["SCSCALE_PROJECT"])
MANIFEST = ROOT / "jingyuan/combat_batch_scaling/outputs/05_fixed_batch_cell_curves/01_sampling_matrices/01_sampling_manifest.tsv"
SEED = 20260819


def atomic_binary(path: Path, values: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    values.tofile(temporary)
    os.replace(temporary, path)


def atomic_text(path: Path, value: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-index", required=True, type=int)
    parser.add_argument("--prefix", required=True, type=Path)
    args = parser.parse_args()
    manifest = pd.read_csv(MANIFEST, sep="\t")
    row = manifest[manifest["manifest_index"] == args.manifest_index]
    if len(row) != 1:
        raise ValueError("Expected exactly one manifest row")
    row = row.iloc[0]
    adata = ad.read_h5ad(str(row["matrix_file"]))
    if adata.shape != (int(row["n_cells"]), int(row["n_genes"])) or "ADT_counts" not in adata.obsm:
        raise ValueError(f"Invalid input matrix for {row['view_id']}")
    sc.pp.filter_cells(adata, min_counts=1)
    if adata.n_obs != int(row["n_cells"]):
        raise ValueError("PCA filtering unexpectedly removed cells")
    adt = adata.obsm["ADT_counts"]
    if hasattr(adt, "toarray"):
        adt = adt.toarray()
    adt = np.asarray(adt, dtype="<i4", order="C")
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat", subset=True)
    sc.tl.pca(adata, n_comps=50, zero_center=True, svd_solver="arpack", random_state=SEED + args.manifest_index)
    pca = np.asarray(adata.obsm["X_pca"], dtype="<f4", order="C")
    if pca.shape != (adata.n_obs, 50) or adt.shape != (adata.n_obs, 192):
        raise ValueError("Unexpected PCA/ADT shape")
    args.prefix.parent.mkdir(parents=True, exist_ok=True)
    atomic_binary(args.prefix.with_suffix(".adt.i32"), adt)
    atomic_text(args.prefix.with_suffix(".adt.dims"), f"{adt.shape[0]}\t{adt.shape[1]}\n")
    atomic_binary(args.prefix.with_suffix(".pca.f32"), pca)
    atomic_text(args.prefix.with_suffix(".pca.dims"), f"{pca.shape[0]}\t{pca.shape[1]}\n")
    atomic_text(args.prefix.with_suffix(".cells"), "\n".join(adata.obs_names.astype(str)) + "\n")
    print(f"Exported {row['view_id']}: PCA={pca.shape}, ADT={adt.shape}", flush=True)


if __name__ == "__main__":
    main()
