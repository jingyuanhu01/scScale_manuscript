"""Validated I/O for raw matrices and prepared method inputs."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


PROJECT = Path(os.environ["SCSCALE_PROJECT"])
PIPELINE = PROJECT / "jingyuan/dogma_seq/representation_benchmark_v2"
RAW_DIR = PIPELINE / "outputs/01_raw_count_matrices"
RAW_MANIFEST = RAW_DIR / "raw_count_manifest.csv"
PREPROCESSED_DIR = PIPELINE / "outputs/02_preprocessed"
REPRESENTATION_DIR = PIPELINE / "outputs/representations"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_raw_counts(adata: ad.AnnData) -> None:
    if not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError("Raw matrix requires unique cell and gene identifiers")
    matrix = adata.X
    values = matrix.data if sp.issparse(matrix) else np.asarray(matrix).ravel()
    if not np.issubdtype(values.dtype, np.integer):
        if not np.all(np.equal(values, np.floor(values))):
            raise ValueError("Raw matrix contains non-integer values")
    if np.any(values < 0) or not np.all(np.isfinite(values)):
        raise ValueError("Raw matrix contains invalid count values")


def load_raw_matrix(
    manifest_index: int,
    manifest_path: Path = RAW_MANIFEST,
) -> tuple[pd.Series, ad.AnnData]:
    manifest = pd.read_csv(manifest_path)
    if manifest_index < 0 or manifest_index >= len(manifest):
        raise IndexError(f"manifest_index must be in 0..{len(manifest) - 1}")
    row = manifest.iloc[manifest_index]
    if int(row["manifest_index"]) != manifest_index:
        raise ValueError("Manifest row order and manifest_index disagree")
    path = Path(row["matrix_file"])
    adata = ad.read_h5ad(path)
    expected = (int(row["n_cells"]), int(row["n_genes"]))
    if adata.shape != expected:
        raise ValueError(f"Raw matrix shape mismatch: {adata.shape} != {expected}")
    validate_raw_counts(adata)
    return row, adata


def eligible_positive_count_cells(adata: ad.AnnData) -> np.ndarray:
    totals = np.asarray(adata.X.sum(axis=1)).ravel()
    return totals > 0


def prepared_output_path(method: str, sample_id: str, feature_policy: str) -> Path:
    return PREPROCESSED_DIR / method / feature_policy / f"{sample_id}.h5ad"


def representation_output_path(method: str, sample_id: str) -> Path:
    return REPRESENTATION_DIR / method / f"{sample_id}.npz"


def atomic_write_h5ad(adata: ad.AnnData, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    network_temporary = path.with_suffix(path.suffix + ".tmp")
    local_root = Path(os.environ.get("TMPDIR", "/tmp"))
    with tempfile.TemporaryDirectory(prefix="dogma_preprocess_", dir=local_root) as temporary:
        local_path = Path(temporary) / path.name
        adata.write_h5ad(local_path, compression="lzf")
        shutil.copyfile(local_path, network_temporary)
    os.replace(network_temporary, path)


def save_prepared(adata: ad.AnnData, path: Path) -> dict:
    metadata = dict(adata.uns["representation_preprocessing"])
    metadata["output_file"] = str(path)
    atomic_write_h5ad(adata, path)
    metadata["output_sha256"] = file_sha256(path)
    sidecar = path.with_suffix(".json")
    temporary = sidecar.with_suffix(".json.tmp")
    with temporary.open("w") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, sidecar)
    return metadata
