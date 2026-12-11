#!/usr/bin/env python3
"""Extract official Geneformer V2-316M CLS embeddings from one matrix."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

common = importlib.import_module("02_common")
REPO = common.PROJECT / "singlecell_representation_models/sources/geneformer"
MODEL = common.PROJECT / "singlecell_representation_models/checkpoints/geneformer"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-index", required=True, type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--forward-batch-size", type=int, default=16)
    parser.add_argument("--nproc", type=int, default=4)
    args = parser.parse_args()

    sys.path.insert(0, str(REPO))
    from geneformer import EmbExtractor, TranscriptomeTokenizer

    row, adata = common.load_input(args.manifest_index)
    destination = common.output_path("geneformer", str(row["sample_id"]))
    if destination.exists() and not args.overwrite:
        print(f"Already complete: {destination}", flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Geneformer requires a visible CUDA GPU")

    started = time.time()
    seed = common.seed_for(row)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    totals = np.asarray(adata.X.sum(axis=1)).ravel()
    adata = adata[totals > 0].copy()
    totals = totals[totals > 0]
    adata.obs["n_counts"] = totals.astype(np.float64)
    adata.obs["cell_id"] = adata.obs_names.astype(str)
    adata.obs["filter_pass"] = np.ones(adata.n_obs, dtype=np.int8)

    temporary_root = Path(os.environ.get("TMPDIR", "/tmp"))
    with tempfile.TemporaryDirectory(
        prefix=f"geneformer_{row['sample_id']}_", dir=temporary_root
    ) as temporary:
        temporary = Path(temporary)
        input_dir = temporary / "input"
        token_dir = temporary / "tokens"
        embedding_dir = temporary / "embeddings"
        input_dir.mkdir()
        token_dir.mkdir()
        embedding_dir.mkdir()
        adata.write_h5ad(input_dir / f"{row['sample_id']}.h5ad", compression="lzf")

        tokenizer = TranscriptomeTokenizer(
            custom_attr_name_dict={"cell_id": "cell_id"},
            nproc=args.nproc,
            chunk_size=512,
            model_version="V2",
        )
        tokenizer.tokenize_data(
            input_dir,
            token_dir,
            str(row["sample_id"]),
            file_format="h5ad",
        )
        dataset_path = token_dir / f"{row['sample_id']}.dataset"
        extractor = EmbExtractor(
            model_type="Pretrained",
            num_classes=0,
            emb_mode="cls",
            max_ncells=None,
            emb_layer=-1,
            emb_label=["cell_id"],
            forward_batch_size=args.forward_batch_size,
            nproc=args.nproc,
            model_version="V2",
        )
        embeddings = extractor.extract_embs(
            MODEL,
            dataset_path,
            embedding_dir,
            str(row["sample_id"]),
            output_torch_embs=False,
        )

    if "cell_id" not in embeddings.columns:
        raise ValueError("Official Geneformer output lacks cell_id")
    cells = embeddings["cell_id"].astype(str).to_numpy()
    latent = embeddings.drop(columns=["cell_id"]).to_numpy(dtype=np.float32)
    common.save_embedding(
        destination,
        latent,
        cells,
        {
            "method": "geneformer",
            "sample_id": str(row["sample_id"]),
            "manifest_index": args.manifest_index,
            "rho": float(row["rho"]),
            "replicate": int(row["replicate"]),
            "n_input_cells": int(row["n_cells"]),
            "n_input_genes": int(row["n_genes"]),
            "preprocessing": "filter zero-count cells; official Geneformer V2 rank-value TranscriptomeTokenizer",
            "model": "Geneformer-V2-316M",
            "pooling": "CLS, emb_layer=-1",
            "model_input_size": 4096,
            "forward_batch_size": args.forward_batch_size,
            "seed": seed,
            "torch_version": torch.__version__,
            "elapsed_seconds": time.time() - started,
        },
    )
    print(f"Saved {destination}: {latent.shape}", flush=True)


if __name__ == "__main__":
    main()
