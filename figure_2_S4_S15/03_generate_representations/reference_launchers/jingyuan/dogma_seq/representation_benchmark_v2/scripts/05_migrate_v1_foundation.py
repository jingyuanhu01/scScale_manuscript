#!/usr/bin/env python
"""Migrate validated v1 foundation embeddings for the identical v2 matrix bank."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PIPELINE = Path(__file__).resolve().parents[1]
PROJECT = Path("/n/holylabs/rongma_lab/Lab/scaling_law")
V1_REPRESENTATIONS = PROJECT / "jingyuan/dogma_seq/pca_scaling_pipeline/outputs/02_representations"
sys.path.insert(0, str(PIPELINE / "src"))

from dogma_repr.adapters import ADAPTERS  # noqa: E402
from dogma_repr.io import (  # noqa: E402
    RAW_MANIFEST,
    eligible_positive_count_cells,
    load_raw_matrix,
    representation_output_path,
)
from dogma_repr.representations import save_representation  # noqa: E402


METHODS = ("scgpt", "geneformer", "scimilarity")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=(*METHODS, "all"), default="all")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    methods = METHODS if args.method == "all" else (args.method,)

    manifest = pd.read_csv(RAW_MANIFEST)
    if not manifest["v1_elementwise_match"].astype(bool).all():
        raise ValueError("Migration requires every v2 raw matrix to match v1 elementwise")

    for index in range(len(manifest)):
        row, raw = load_raw_matrix(index)
        eligible_cells = raw.obs_names.to_numpy(dtype=str)[eligible_positive_count_cells(raw)]
        eligible_index = pd.Index(eligible_cells)
        for method in methods:
            source = V1_REPRESENTATIONS / method / f"{row['sample_id']}.npz"
            destination = representation_output_path(method, str(row["sample_id"]))
            if destination.exists() and not args.overwrite:
                print(f"SKIP existing {destination}")
                continue
            with np.load(source, allow_pickle=False) as archive:
                latent = np.asarray(archive["latent"], dtype=np.float32)
                cells = archive["cells"].astype(str)
                source_metadata = json.loads(str(archive["metadata_json"].item()))
            positions = eligible_index.get_indexer(cells)
            if np.any(positions < 0) or len(np.unique(cells)) != len(cells):
                raise ValueError(f"{method} cells are not a unique subset of v2 eligible cells for index {index}")
            reorder = np.argsort(positions)
            source_order_was_canonical = bool(np.array_equal(reorder, np.arange(len(cells))))
            latent = latent[reorder]
            cells = cells[reorder]
            spec = ADAPTERS[method]
            metadata = {
                "method": method,
                "family": spec.family,
                "recipe": spec.recipe,
                "recipe_version": "1.0.0",
                "feature_policy": "native_independent",
                "training_policy": spec.training_policy,
                "environment": spec.environment,
                "native_preprocessing_owner": spec.native_preprocessing_owner,
                "sample_id": str(row["sample_id"]),
                "manifest_index": int(row["manifest_index"]),
                "rho": float(row["rho"]),
                "replicate": int(row["replicate"]),
                "input_matrix_file": str(row["matrix_file"]),
                "input_matrix_content_sha256": str(row["matrix_content_sha256"]),
                "n_input_cells": int(raw.n_obs),
                "n_eligible_cells": int(len(eligible_cells)),
                "n_retained_cells": int(len(cells)),
                "n_zero_count_cells_excluded": int(raw.n_obs - len(eligible_cells)),
                "n_model_unmappable_cells_excluded": int(len(eligible_cells) - len(cells)),
                "n_input_genes": int(raw.n_vars),
                "n_prepared_genes": int(raw.n_vars),
                "target_modalities_used": False,
                "labels_used": False,
                "transductive": False,
                "migration_source": str(source),
                "migration_basis": "v2 raw count matrix validated elementwise identical to v1; same pinned checkpoint and official inference output reused",
                "source_cell_order_was_canonical": source_order_was_canonical,
                "cell_order_normalization": "rows reordered to canonical v2 eligible-cell order by unique cell identifier",
                "source_metadata": source_metadata,
            }
            save_representation(destination, latent, cells, metadata)
            print(f"SUCCESS migrated method={method} sample={row['sample_id']} shape={latent.shape}")


if __name__ == "__main__":
    main()
