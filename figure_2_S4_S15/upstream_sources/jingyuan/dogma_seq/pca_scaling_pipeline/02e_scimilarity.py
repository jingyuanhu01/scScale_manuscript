#!/usr/bin/env python3
"""Extract native SCimilarity embeddings from one full-gene matrix."""

from __future__ import annotations

import argparse
import importlib
import time
from pathlib import Path

import numpy as np
import torch
import zarr

common = importlib.import_module("02_common")
LAYER = common.PROJECT / "foundation_panelB_gpu_transfer_bundle/Application/Layer 1A"
MODEL_FILES = ("encoder.ckpt", "gene_order.tsv", "layer_sizes.json", "label_ints.csv")


def resolve_model_dir(root: Path) -> Path:
    if all((root / name).is_file() for name in MODEL_FILES):
        return root
    candidates = sorted(
        checkpoint.parent
        for checkpoint in root.rglob("encoder.ckpt")
        if all((checkpoint.parent / name).is_file() for name in MODEL_FILES)
    )
    preferred = [path for path in candidates if path.name == "model_v1.1"]
    if len(preferred) == 1:
        return preferred[0]
    if len(candidates) != 1:
        raise RuntimeError(f"Could not uniquely resolve SCimilarity model: {candidates}")
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-index", required=True, type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--buffer-size", type=int, default=1024)
    args = parser.parse_args()

    if not hasattr(zarr.core, "Array") and hasattr(zarr, "Array"):
        zarr.core.Array = zarr.Array
    from scimilarity.cell_embedding import CellEmbedding
    from scimilarity.utils import align_dataset, lognorm_counts

    row, adata = common.load_input(args.manifest_index)
    destination = common.output_path("scimilarity", str(row["sample_id"]))
    if destination.exists() and not args.overwrite:
        print(f"Already complete: {destination}", flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("SCimilarity requires a visible CUDA GPU")

    started = time.time()
    seed = common.seed_for(row)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    model_dir = resolve_model_dir(common.PROJECT / "singlecell_representation_models/checkpoints/scimilarity")
    embedder = CellEmbedding(model_path=str(model_dir), use_gpu=True)
    gene_order = set(embedder.gene_order)
    mapped = np.asarray([gene in gene_order for gene in adata.var_names])
    mapped_totals = np.asarray(adata.X[:, mapped].sum(axis=1)).ravel()
    adata = adata[mapped_totals > 0].copy()
    adata.layers["counts"] = adata.X.copy()
    aligned = align_dataset(adata, embedder.gene_order, keep_obsm=False)
    aligned = lognorm_counts(aligned)
    latent = np.asarray(
        embedder.get_embeddings(aligned.X, buffer_size=args.buffer_size),
        dtype=np.float32,
    )
    common.save_embedding(
        destination,
        latent,
        aligned.obs_names.to_numpy(dtype=str),
        {
            "method": "scimilarity",
            "sample_id": str(row["sample_id"]),
            "manifest_index": args.manifest_index,
            "rho": float(row["rho"]),
            "replicate": int(row["replicate"]),
            "n_input_cells": int(row["n_cells"]),
            "n_input_genes": int(row["n_genes"]),
            "n_genes_in_model_order": int(mapped.sum()),
            "preprocessing": "filter cells with zero model-gene counts; official align_dataset; TP10K/log1p lognorm_counts",
            "dimension_reduction": "none; native SCimilarity latent",
            "buffer_size": args.buffer_size,
            "checkpoint": str(model_dir / "encoder.ckpt"),
            "seed": seed,
            "torch_version": torch.__version__,
            "zarr_version": zarr.__version__,
            "elapsed_seconds": time.time() - started,
        },
    )
    print(f"Saved {destination}: {latent.shape}", flush=True)


if __name__ == "__main__":
    main()
