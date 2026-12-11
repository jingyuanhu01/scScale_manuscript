#!/usr/bin/env python3
"""Extract official pretrained scGPT cell embeddings from one matrix."""

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

common = importlib.import_module("02_common")

LAYER = common.PROJECT / "foundation_panelB_gpu_transfer_bundle/Application/Layer 1A"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-index", required=True, type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=1200)
    args = parser.parse_args()

    model_dir = common.PROJECT / "singlecell_representation_models/checkpoints/scgpt"
    sys.path.insert(0, str(common.PROJECT / "singlecell_representation_models/sources/scgpt"))
    from scgpt.tasks.cell_emb import embed_data

    row, adata = common.load_input(args.manifest_index)
    destination = common.output_path("scgpt", str(row["sample_id"]))
    if destination.exists() and not args.overwrite:
        print(f"Already complete: {destination}", flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("scGPT requires a visible CUDA GPU")

    started = time.time()
    seed = common.seed_for(row)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    with (model_dir / "vocab.json").open() as handle:
        vocabulary = json.load(handle)
    mapped = np.asarray([gene in vocabulary for gene in adata.var_names])
    mapped_totals = np.asarray(adata.X[:, mapped].sum(axis=1)).ravel()
    keep = mapped_totals > 0
    adata = adata[keep].copy()
    embedded = embed_data(
        adata,
        model_dir=model_dir,
        gene_col="gene_symbol",
        max_length=args.max_length,
        batch_size=args.batch_size,
        device="cuda",
        use_fast_transformer=False,
        return_new_adata=False,
    )
    latent = np.asarray(embedded.obsm["X_scGPT"], dtype=np.float32)
    cells = embedded.obs_names.to_numpy(dtype=str)
    common.save_embedding(
        destination,
        latent,
        cells,
        {
            "method": "scgpt",
            "sample_id": str(row["sample_id"]),
            "manifest_index": args.manifest_index,
            "rho": float(row["rho"]),
            "replicate": int(row["replicate"]),
            "n_input_cells": int(len(keep)),
            "n_input_genes": int(row["n_genes"]),
            "n_genes_in_checkpoint_vocab": int(mapped.sum()),
            "preprocessing": "filter cells with zero checkpoint-vocabulary counts; official scGPT tokenization and 51-bin DataCollator",
            "pooling": "official CLS embedding with L2 normalization",
            "max_length": args.max_length,
            "batch_size": args.batch_size,
            "checkpoint": str(model_dir / "best_model.pt"),
            "seed": seed,
            "torch_version": torch.__version__,
            "elapsed_seconds": time.time() - started,
        },
    )
    print(f"Saved {destination}: {latent.shape}", flush=True)


if __name__ == "__main__":
    main()
