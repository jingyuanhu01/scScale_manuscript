"""Common representation output contract and validation."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np


DEFAULT_SEED = 20260820


def validate_representation(latent: np.ndarray, cells: np.ndarray) -> dict:
    latent = np.asarray(latent)
    cells = np.asarray(cells, dtype=str)
    if latent.ndim != 2 or not latent.shape[0] or not latent.shape[1]:
        raise ValueError(f"latent must be a nonempty 2D array; got {latent.shape}")
    if latent.shape[0] != len(cells):
        raise ValueError("latent rows and cell identifiers disagree")
    if len(np.unique(cells)) != len(cells):
        raise ValueError("cell identifiers are not unique")
    if not np.all(np.isfinite(latent)):
        raise ValueError("latent contains non-finite values")
    centered = latent.astype(np.float64, copy=False) - latent.mean(axis=0)
    column_sd = centered.std(axis=0)
    nonconstant = int(np.count_nonzero(column_sd > 1e-8))
    if nonconstant == 0:
        raise ValueError("all latent dimensions are constant")
    # An exact SVD of (roughly 22k cells x hundreds or thousands of native features)
    # is a substantial second analysis rather than a file-integrity check.
    # For wide foundation embeddings, a deterministic spread of rows provides
    # a conservative rank lower bound and still detects numerical collapse.
    rank_validation_rows = int(centered.shape[0])
    rank_is_lower_bound = False
    rank_input = centered
    if centered.shape[1] > 256 and centered.shape[0] > 512:
        row_index = np.linspace(0, centered.shape[0] - 1, 512, dtype=int)
        rank_input = centered[row_index]
        rank_validation_rows = int(len(row_index))
        rank_is_lower_bound = True
    rank = int(np.linalg.matrix_rank(rank_input, tol=1e-7))
    if rank == 0:
        raise ValueError("latent representation is numerically collapsed")
    return {
        "n_cells": int(latent.shape[0]),
        "native_dimension": int(latent.shape[1]),
        "nonconstant_dimensions": nonconstant,
        "numerical_rank": rank,
        "rank_validation_rows": rank_validation_rows,
        "numerical_rank_is_lower_bound": rank_is_lower_bound,
    }


def save_representation(
    path: Path,
    latent: np.ndarray,
    cells: np.ndarray,
    metadata: dict,
) -> dict:
    latent = np.asarray(latent, dtype=np.float32)
    cells = np.asarray(cells, dtype=str)
    validation = validate_representation(latent, cells)
    complete_metadata = {**metadata, **validation, "output_file": str(path)}
    path.parent.mkdir(parents=True, exist_ok=True)
    local_root = Path(os.environ.get("TMPDIR", "/tmp"))
    with tempfile.TemporaryDirectory(prefix="dogma_repr_", dir=local_root) as temporary:
        local_path = Path(temporary) / path.name
        np.savez_compressed(
            local_path,
            latent=latent,
            cells=cells,
            metadata_json=np.asarray(json.dumps(complete_metadata, sort_keys=True)),
        )
        network_temporary = path.with_suffix(".npz.tmp")
        with local_path.open("rb") as source, network_temporary.open("wb") as target:
            while block := source.read(4 * 1024 * 1024):
                target.write(block)
        os.replace(network_temporary, path)
    return complete_metadata


def validate_representation_file(path: Path, expected_cells: np.ndarray | None = None) -> dict:
    with np.load(path, allow_pickle=False) as result:
        latent = result["latent"]
        cells = result["cells"].astype(str)
        metadata = json.loads(str(result["metadata_json"].item()))
    validation = validate_representation(latent, cells)
    if expected_cells is not None and not np.array_equal(cells, np.asarray(expected_cells, dtype=str)):
        raise ValueError("saved cells differ from the canonical eligible-cell sequence")
    if int(metadata["native_dimension"]) != validation["native_dimension"]:
        raise ValueError("metadata native_dimension disagrees with latent array")
    return {**metadata, **validation}
