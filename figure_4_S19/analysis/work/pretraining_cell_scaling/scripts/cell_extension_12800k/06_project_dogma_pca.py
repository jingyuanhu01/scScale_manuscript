#!/usr/bin/env python
"""Project fixed DOGMA RNA through all frozen scTab PCA bases."""

from __future__ import annotations

import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


LAB_ROOT = Path("@ROOT@")
ROOT = Path("@ROOT@/work/pretraining_cell_scaling")
PANEL_FILE = ROOT / "manifests" / "pca" / "sctab_hvg_2000.tsv"
BASIS_ROOT = ROOT / "outputs" / "cell_extension_12800k" / "pca_bases"
OUTPUT_ROOT = ROOT / "outputs" / "cell_extension_12800k" / "dogma_pca_projections"
SCTAB_FEATURE_SOURCE = ROOT / "data" / "nested_raw" / "seed_0" / "sctab_seed0_n2220_raw.h5ad"
DOGMA_FILE = (
    LAB_ROOT
    / "work/dogma_seq/pca_scaling_pipeline/outputs/01_umi_matrices/01_umi_rho100_rep01.h5ad"
)
COMMON_CELLS_FILE = (
    LAB_ROOT
    / "work/dogma_seq/pca_scaling_pipeline/outputs/03_umi_scaling/03_common_cells.txt"
)
TARGET_SUM = 10_000.0


def atomic_text(path: Path, value: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value)
    os.replace(temporary, path)


def atomic_binary(path: Path, values: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    values.tofile(temporary)
    os.replace(temporary, path)


def main() -> None:
    basis_root = Path(os.environ.get("PRETRAINING_UMI_BASIS_ROOT", BASIS_ROOT))
    output_root = Path(os.environ.get("PRETRAINING_UMI_OUTPUT_ROOT", OUTPUT_ROOT))
    expected_bases = int(os.environ.get("PRETRAINING_UMI_EXPECTED_COUNT", "3"))
    panel = pd.read_csv(PANEL_FILE, sep="\t")
    panel_genes = panel["feature_id"].astype(str).to_numpy()
    if len(panel_genes) != 2_000 or len(set(panel_genes)) != 2_000:
        raise ValueError("Invalid fixed gene panel")

    sctab = ad.read_h5ad(SCTAB_FEATURE_SOURCE, backed="r")
    sctab_universe = set(sctab.var_names.astype(str))
    if len(sctab_universe) != 19_331 or not set(panel_genes).issubset(sctab_universe):
        raise ValueError("Invalid scTab feature universe")
    sctab.file.close()

    dogma = ad.read_h5ad(DOGMA_FILE)
    if not sp.issparse(dogma.X) or "ensembl_id" not in dogma.var:
        raise ValueError("DOGMA input must contain sparse raw counts and Ensembl IDs")
    common_cells = pd.Index(COMMON_CELLS_FILE.read_text().splitlines(), dtype=str)
    cell_positions = dogma.obs_names.get_indexer(common_cells)
    if len(common_cells) != 21_524 or np.any(cell_positions < 0):
        raise ValueError("DOGMA common-cell bank does not align to the raw matrix")
    counts = sp.csr_matrix(dogma.X[cell_positions, :], dtype=np.float64)
    if np.any(counts.data < 0):
        raise ValueError("Negative DOGMA RNA counts detected")

    dogma_ensembl = dogma.var["ensembl_id"].astype(str).to_numpy()
    universe_mask = np.fromiter(
        (gene in sctab_universe for gene in dogma_ensembl), dtype=bool, count=len(dogma_ensembl)
    )
    matched_universe = set(dogma_ensembl[universe_mask])
    missing_universe = sorted(sctab_universe.difference(matched_universe))
    totals = np.asarray(counts[:, universe_mask].sum(axis=1)).ravel()
    if np.any(~np.isfinite(totals)) or np.any(totals <= 0):
        raise ValueError("Invalid DOGMA library sizes over the scTab gene universe")

    panel_lookup = {gene: index for index, gene in enumerate(panel_genes)}
    source_columns: list[int] = []
    target_columns: list[int] = []
    for source, gene in enumerate(dogma_ensembl):
        target = panel_lookup.get(gene)
        if target is not None:
            source_columns.append(source)
            target_columns.append(target)
    mapping = sp.csr_matrix(
        (np.ones(len(source_columns)), (source_columns, target_columns)),
        shape=(dogma.n_vars, len(panel_genes)),
    )
    panel_counts = counts @ mapping
    scale = TARGET_SUM / totals
    panel_expression = sp.diags(scale) @ panel_counts
    panel_expression.data = np.log1p(panel_expression.data)
    panel_expression = sp.csr_matrix(panel_expression)
    present_panel = set(dogma_ensembl).intersection(panel_genes)
    missing_panel = sorted(set(panel_genes).difference(present_panel))

    basis_directories = sorted(path.parent for path in basis_root.glob("*/_SUCCESS"))
    if len(basis_directories) != expected_bases:
        raise ValueError(f"Expected {expected_bases} complete PCA bases, found {len(basis_directories)}")
    output_root.mkdir(parents=True, exist_ok=True)
    atomic_text(output_root / "cells.txt", "\n".join(common_cells) + "\n")
    summary_rows: list[dict[str, object]] = []
    for basis_dir in basis_directories:
        basis_id = basis_dir.name
        prior = output_root / basis_id
        if all((prior / f).exists() for f in ("scores.f32", "scores.dims", "metadata.json")):
            if (prior / "scores.f32").stat().st_size != 21524 * 10 * 4:
                raise ValueError(f"Invalid existing projection size: {basis_id}")
            summary_rows.append(json.loads((prior / "metadata.json").read_text()))
            continue
        basis = np.load(basis_dir / "basis.npz", allow_pickle=False)
        basis_genes = basis["feature_id"].astype(str)
        if not np.array_equal(basis_genes, panel_genes):
            raise ValueError(f"Gene order mismatch in {basis_id}")
        mean = np.asarray(basis["gene_mean"], dtype=np.float64)
        loadings = np.asarray(basis["loadings"], dtype=np.float64)
        if mean.shape != (2_000,) or loadings.shape != (2_000, 10):
            raise ValueError(f"Invalid dimensions in {basis_id}")
        scores = np.asarray(panel_expression @ loadings - mean @ loadings, dtype=np.float32)
        if scores.shape != (len(common_cells), 10) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid DOGMA projection for {basis_id}")
        variances = scores.var(axis=0, ddof=1)
        if np.any(variances <= 0):
            raise ValueError(f"Degenerate DOGMA projection for {basis_id}")

        destination = output_root / basis_id
        destination.mkdir(parents=True, exist_ok=True)
        atomic_binary(destination / "scores.f32", np.asarray(scores, dtype="<f4", order="C"))
        atomic_text(destination / "scores.dims", f"{scores.shape[0]}\t{scores.shape[1]}\n")
        metadata = json.loads((basis_dir / "metadata.json").read_text())
        metadata.update(
            {
                "dogma_source": str(DOGMA_FILE),
                "dogma_cells": len(common_cells),
                "dogma_normalization": "normalize_total target_sum=10000 over genes in the 19331-gene scTab universe; log1p",
                "dogma_centering": "subtract frozen scTab training means only",
                "dogma_matched_sctab_universe_genes": len(matched_universe),
                "dogma_missing_sctab_universe_genes": len(missing_universe),
                "dogma_matched_panel_genes": len(present_panel),
                "dogma_missing_panel_genes": len(missing_panel),
                "score_variance": variances.astype(float).tolist(),
            }
        )
        atomic_text(destination / "metadata.json", json.dumps(metadata, indent=2) + "\n")
        summary_rows.append(metadata)
        print(f"Projected {basis_id}: {scores.shape}", flush=True)

    summary = pd.DataFrame(summary_rows)
    temporary = output_root / "projection_manifest.tsv.tmp"
    summary.to_csv(temporary, sep="\t", index=False)
    os.replace(temporary, output_root / "projection_manifest.tsv")
    atomic_text(
        output_root / "feature_alignment.json",
        json.dumps(
            {
                "sctab_universe_genes": len(sctab_universe),
                "dogma_matched_sctab_universe_genes": len(matched_universe),
                "dogma_missing_sctab_universe_genes": missing_universe,
                "panel_genes": len(panel_genes),
                "dogma_matched_panel_genes": len(present_panel),
                "dogma_missing_panel_genes": missing_panel,
            },
            indent=2,
        )
        + "\n",
    )
    atomic_text(output_root / "_SUCCESS", f"{expected_bases} projections complete\n")


if __name__ == "__main__":
    main()
