#!/usr/bin/env python3
"""Generate the canonical v2 DOGMA-seq raw-count UMI-thinning bank.

The sampling design and RNG seeds intentionally match v1. V2 writes an
independent bank and verifies every generated sparse matrix against v1 when the
reference bank is available. No normalization or feature filtering occurs here.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp


PROJECT = Path(os.environ["SCSCALE_PROJECT"])
RELATIVE_PIPELINE = Path("jingyuan/dogma_seq/representation_benchmark_v2")
SOURCE_BASE = Path("jingyuan/dogma_seq/outputs/log_grid_n500_u25/base")
FEATURE_TABLE = Path(
    "jingyuan/dogma_seq/data/processed/"
    "GSM5065531_DIG_CTRL_GExp_ATAC_filtered_features.tsv.gz"
)
V1_BANK = Path("jingyuan/dogma_seq/pca_scaling_pipeline/outputs/01_umi_matrices")

RATES = (0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.85, 1.00)
REPLICATES = 5
SEED_BASE = 20260809
SEED_BLOCK = {
    0.05: 0,
    0.10: 5,
    0.20: 10,
    0.35: 15,
    0.50: 20,
    0.70: 25,
    0.85: 30,
    0.01: 35,
    0.02: 40,
}


def read_gzip_lines(path: Path) -> list[str]:
    with gzip.open(path, "rt") as handle:
        return [line.rstrip("\n") for line in handle]


def digest_file(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def matrix_fingerprint(matrix: sp.csr_matrix, cells: list[str], genes: list[str]) -> str:
    """Stable content hash independent of HDF5 serialization details."""
    matrix = sp.csr_matrix(matrix, dtype=np.int32)
    digest = hashlib.sha256()
    for value in (matrix.shape, matrix.indptr, matrix.indices, matrix.data):
        digest.update(np.asarray(value).tobytes(order="C"))
    digest.update("\n".join(cells).encode())
    digest.update("\n".join(genes).encode())
    return digest.hexdigest()


def atomic_write_h5ad(adata: ad.AnnData, path: Path) -> None:
    network_temporary = path.with_suffix(path.suffix + ".tmp")
    local_root = Path(os.environ.get("TMPDIR", "/tmp"))
    with tempfile.TemporaryDirectory(prefix="dogma_v2_umi_", dir=local_root) as temporary:
        local_path = Path(temporary) / path.name
        adata.write_h5ad(local_path, compression="lzf")
        shutil.copyfile(local_path, network_temporary)
    os.replace(network_temporary, path)


def thin_counts(counts: sp.csr_matrix, rho: float, seed: int | None) -> sp.csr_matrix:
    if rho == 1.0:
        return counts.copy()
    rng = np.random.default_rng(seed)
    sampled = counts.copy()
    sampled.data = rng.binomial(sampled.data, rho).astype(np.int32, copy=False)
    sampled.eliminate_zeros()
    return sampled


def design() -> list[dict]:
    rows: list[dict] = []
    for rho in RATES:
        replicates = (1,) if rho == 1.0 else range(1, REPLICATES + 1)
        for replicate in replicates:
            seed = None if rho == 1.0 else SEED_BASE + SEED_BLOCK[rho] + replicate
            rows.append(
                {
                    "manifest_index": len(rows),
                    "sample_id": f"01_umi_rho{round(100 * rho):03d}_rep{replicate:02d}",
                    "rho": rho,
                    "replicate": replicate,
                    "seed": seed,
                }
            )
    return rows


def sparse_equal(left: sp.csr_matrix, right: sp.csr_matrix) -> bool:
    left = sp.csr_matrix(left)
    right = sp.csr_matrix(right)
    return left.shape == right.shape and (left != right).nnz == 0


def load_canonical_inputs(project: Path) -> tuple[sp.csr_matrix, list[str], list[str], pd.DataFrame, pd.DataFrame, dict[str, Path]]:
    base = project / SOURCE_BASE
    paths = {
        "counts": base / "counts_all_genes_by_cells.mtx.gz",
        "features": base / "features_all_genes.tsv.gz",
        "barcodes": base / "barcodes.tsv.gz",
        "metadata": base / "metadata.csv.gz",
        "ensembl_features": project / FEATURE_TABLE,
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing canonical inputs:\n" + "\n".join(missing))

    genes_by_cells = scipy.io.mmread(paths["counts"])
    counts = sp.csr_matrix(genes_by_cells.transpose(), dtype=np.int32)
    genes = read_gzip_lines(paths["features"])
    cells = read_gzip_lines(paths["barcodes"])
    metadata = pd.read_csv(paths["metadata"], index_col=0)
    metadata.index = metadata.index.astype(str)
    metadata = metadata.loc[cells].copy()
    metadata.index = pd.Index(cells, name="cell")

    features = pd.read_csv(
        paths["ensembl_features"], sep="\t", header=None,
        names=["ensembl_id", "gene_symbol", "feature_type", "chrom", "start", "end"],
        dtype=str,
    )
    features = features.loc[features["feature_type"].eq("Gene Expression")].reset_index(drop=True)
    compatible = np.asarray([
        observed == expected or observed.startswith(expected + ".")
        for observed, expected in zip(genes, features["gene_symbol"])
    ])
    if (
        counts.shape != (21902, 36601)
        or counts.shape != (len(cells), len(genes))
        or len(features) != len(genes)
        or not compatible.all()
        or len(set(cells)) != len(cells)
        or len(set(genes)) != len(genes)
        or np.any(counts.data < 0)
        or not np.issubdtype(counts.dtype, np.integer)
    ):
        raise ValueError("Canonical count, cell, symbol, and Ensembl inputs disagree")
    if float(np.median(np.asarray(counts.sum(axis=1)).ravel())) != 2488:
        raise ValueError("Unexpected full-depth median RNA UMI")

    var = pd.DataFrame(
        {
            "gene_symbol": genes,
            "ensembl_id": features["ensembl_id"].str.split(".").str[0].to_numpy(),
            "feature_type": "Gene Expression",
        },
        index=pd.Index(genes, name="gene"),
    )
    return counts, cells, genes, metadata, var, paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-v1-comparison", action="store_true")
    args = parser.parse_args()

    project = args.project.resolve()
    output = project / RELATIVE_PIPELINE / "outputs/01_raw_count_matrices"
    manifest_path = output / "raw_count_manifest.csv"
    output.mkdir(parents=True, exist_ok=True)
    rows = design()
    expected = [output / f"{row['sample_id']}.h5ad" for row in rows]
    if manifest_path.exists() and not args.overwrite:
        manifest = pd.read_csv(manifest_path)
        if len(manifest) == len(rows) and all(path.is_file() for path in expected):
            print(f"V2 raw-count bank already complete: {manifest_path}")
            return
        raise RuntimeError("V2 raw-count bank is incomplete; use --overwrite to regenerate")

    print("Reading canonical all-gene raw counts", flush=True)
    counts, cells, genes, metadata, var, input_paths = load_canonical_inputs(project)
    v1_bank = project / V1_BANK
    summaries: list[dict] = []

    for index, row in enumerate(rows, start=1):
        print(f"[{index:02d}/{len(rows):02d}] {row['sample_id']} rho={row['rho']:.2f}", flush=True)
        sampled = thin_counts(counts, row["rho"], row["seed"])
        if not np.issubdtype(sampled.dtype, np.integer) or np.any(sampled.data < 0):
            raise ValueError(f"Non-count values generated for {row['sample_id']}")
        totals = np.asarray(sampled.sum(axis=1)).ravel()
        destination = output / f"{row['sample_id']}.h5ad"
        adata = ad.AnnData(X=sampled, obs=metadata.copy(), var=var.copy())
        adata.uns["umi_subsampling"] = {
            "sample_id": row["sample_id"],
            "rho": float(row["rho"]),
            "replicate": int(row["replicate"]),
            "seed": -1 if row["seed"] is None else int(row["seed"]),
            "sampling_rule": "independent binomial thinning of all raw RNA counts",
            "preprocessing": "none; X contains raw integer RNA counts",
        }

        v1_match = None
        v1_path = v1_bank / destination.name
        if not args.skip_v1_comparison and v1_path.is_file():
            reference = ad.read_h5ad(v1_path)
            v1_match = (
                reference.obs_names.equals(adata.obs_names)
                and reference.var_names.equals(adata.var_names)
                and sparse_equal(reference.X, sampled)
            )
            if not v1_match:
                raise ValueError(f"Generated matrix differs from v1: {row['sample_id']}")
            del reference

        content_sha256 = matrix_fingerprint(sampled, cells, genes)
        atomic_write_h5ad(adata, destination)
        summaries.append(
            {
                **row,
                "n_genes": adata.n_vars,
                "n_cells": adata.n_obs,
                "median_total_rna_umi": float(np.median(totals)),
                "mean_total_rna_umi": float(np.mean(totals)),
                "zero_total_rna_cells": int(np.count_nonzero(totals == 0)),
                "nnz": int(sampled.nnz),
                "matrix_file": str(destination),
                "file_sha256": digest_file(destination),
                "matrix_content_sha256": content_sha256,
                "source_counts": str(input_paths["counts"]),
                "v1_matrix_file": str(v1_path) if v1_path.is_file() else "",
                "v1_elementwise_match": v1_match,
                "sampling_rule": "independent binomial thinning of all raw RNA counts",
            }
        )
        del adata, sampled, totals

    manifest = pd.DataFrame(summaries)
    temporary = manifest_path.with_suffix(".csv.tmp")
    manifest.to_csv(temporary, index=False)
    os.replace(temporary, manifest_path)

    for row in manifest.itertuples(index=False):
        backed = ad.read_h5ad(row.matrix_file, backed="r")
        if backed.shape != (21902, 36601):
            raise ValueError(f"Invalid saved shape for {row.sample_id}: {backed.shape}")
        if not np.array_equal(backed.obs_names.to_numpy(dtype=str), np.asarray(cells)):
            raise ValueError(f"Cell order changed in {row.sample_id}")
        if not np.array_equal(backed.var_names.to_numpy(dtype=str), np.asarray(genes)):
            raise ValueError(f"Gene order changed in {row.sample_id}")
        backed.file.close()

    print(manifest[["rho", "replicate", "median_total_rna_umi", "zero_total_rna_cells"]].to_string(index=False))
    print(f"Wrote {len(manifest)} raw-count matrices and manifest to {output}")


if __name__ == "__main__":
    main()
