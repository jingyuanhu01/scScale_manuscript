#!/usr/bin/env python3
"""COMBAT-specific, auditable I/O for the validated representation scripts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


PROJECT = Path(os.environ["SCSCALE_PROJECT"])
PIPELINE = PROJECT / "jingyuan/combat_batch_scaling/representation_pipeline"
RUN = PROJECT / "jingyuan/combat_batch_scaling/outputs/02_fixed10k_representation_bank"
INPUT_DIR = RUN / "01_sampling_matrices"
MANIFEST = INPUT_DIR / "01_sampling_manifest.tsv"
OUTPUT_DIR = RUN / "02_representations"
_ROWS: dict[str, pd.Series] = {}


def load_input(manifest_index: int) -> tuple[pd.Series, ad.AnnData]:
    manifest = pd.read_csv(MANIFEST, sep="\t")
    if manifest_index < 0 or manifest_index >= len(manifest):
        raise IndexError(f"manifest_index must be in 0..{len(manifest) - 1}")
    row = manifest.iloc[manifest_index]
    if int(row["manifest_index"]) != manifest_index:
        raise ValueError("Manifest row order and manifest_index disagree")
    adata = ad.read_h5ad(row["matrix_file"])
    if adata.shape != (int(row["n_cells"]), int(row["n_genes"])):
        raise ValueError(f"Input shape mismatch for {row['sample_id']}: {adata.shape}")
    if not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError("Input cell and gene identifiers must be unique")
    _ROWS[str(row["sample_id"])] = row
    return row, adata


def seed_for(row: pd.Series) -> int:
    return int(row["seed"])


def output_path(method: str, sample_id: str) -> Path:
    path = OUTPUT_DIR / method / f"{sample_id}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_embedding(path: Path, latent: np.ndarray, cells: np.ndarray, metadata: dict) -> None:
    latent = np.asarray(latent, dtype=np.float32)
    cells = np.asarray(cells, dtype=str)
    if latent.ndim != 2 or latent.shape[0] != len(cells):
        raise ValueError(f"Embedding/cell shape mismatch: {latent.shape}, {len(cells)}")
    if latent.shape[0] < 1 or latent.shape[1] < 1 or not np.all(np.isfinite(latent)):
        raise ValueError("Embedding must be nonempty and finite")
    if len(np.unique(cells)) != len(cells):
        raise ValueError("Embedding contains duplicate cell identifiers")
    sample_id = str(metadata["sample_id"])
    row = _ROWS[sample_id]
    metadata.pop("rho", None)
    metadata = {
        **metadata,
        "view_id": sample_id,
        "n_participants": int(row["n_participants"]),
        "total_cells": int(row["n_cells"]),
        "n_retained_cells": int(latent.shape[0]),
        "embedding_dimensions": int(latent.shape[1]),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            latent=latent,
            cells=cells,
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        )
    os.replace(temporary, path)


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
