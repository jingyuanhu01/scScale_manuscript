#!/usr/bin/env python
"""Run Python-API foundation models on one canonical DOGMA raw matrix."""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

PIPELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE / "src"))

from dogma_repr.adapters import adapter_for_method  # noqa: E402
from dogma_repr.io import representation_output_path  # noqa: E402
from dogma_repr.representations import DEFAULT_SEED, save_representation  # noqa: E402

PROJECT = Path(os.environ["SCSCALE_PROJECT"])
STORE = PROJECT / "singlecell_representation_models"
CHECKPOINTS = STORE / "checkpoints"


def align_sparse(adata: ad.AnnData, source_genes: np.ndarray, target_genes: np.ndarray) -> sp.csr_matrix:
    """Reindex columns to a frozen vocabulary, zero-padding missing genes."""
    target_position = {str(gene): i for i, gene in enumerate(target_genes)}
    source_to_target = np.asarray([target_position.get(str(gene), -1) for gene in source_genes], dtype=np.int64)
    counts = adata.X.tocoo() if sp.issparse(adata.X) else sp.coo_matrix(adata.X)
    keep = source_to_target[counts.col] >= 0
    return sp.coo_matrix(
        (counts.data[keep], (counts.row[keep], source_to_target[counts.col[keep]])),
        shape=(adata.n_obs, len(target_genes)),
    ).tocsr()


def run_cellplm(prepared: ad.AnnData, batch_size: int) -> tuple[np.ndarray, dict]:
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch
    from CellPLM.pipeline.cell_embedding import CellEmbeddingPipeline

    checkpoint_dir = CHECKPOINTS / "cellplm/20231027_85M"
    model_input = prepared.copy()
    if "ensembl_id" not in model_input.var:
        raise KeyError("DOGMA raw matrix lacks var['ensembl_id']")
    model_input.var_names = model_input.var["ensembl_id"].astype(str)
    model_input.var_names_make_unique()
    pipeline = CellEmbeddingPipeline("20231027_85M", pretrain_directory=str(checkpoint_dir))
    latent = pipeline.predict(
        model_input,
        inference_config={"batch_size": batch_size},
        ensembl_auto_conversion=False,
        device=torch.device("cuda"),
    )
    return latent.detach().cpu().numpy().astype(np.float32), {
        "checkpoint": str(checkpoint_dir / "20231027_85M.best.ckpt"),
        "official_api": "CellPLM.pipeline.cell_embedding.CellEmbeddingPipeline.predict",
        "batch_size": batch_size,
        "gene_identifier": "Ensembl ID (version stripped in canonical DOGMA input)",
    }


def run_nicheformer(prepared: ad.AnnData, batch_size: int) -> tuple[np.ndarray, dict]:
    import torch
    from transformers import AutoModelForMaskedLM

    checkpoint = CHECKPOINTS / "nicheformer"
    reference = ad.read_h5ad(checkpoint / "model.h5ad", backed="r")
    target_genes = reference.var_names.to_numpy(dtype=str)
    reference.file.close()
    source_genes = prepared.var["ensembl_id"].astype(str).to_numpy() if "ensembl_id" in prepared.var else prepared.var_names.to_numpy(dtype=str)
    # The checkpoint tokenizer normalizes in-place and therefore requires a
    # floating array even though the semantic input is raw integer counts.
    aligned = align_sparse(prepared, source_genes, target_genes).astype(np.float32)
    model_input = ad.AnnData(X=aligned, obs=prepared.obs.copy(), var=pd.DataFrame(index=target_genes))
    # DOGMA is dissociated human 10x transcriptomics. Nicheformer has no
    # Multiome/DOGMA token; the authors' broad 10x transcription token is the
    # closest checkpoint-native category and is recorded explicitly.
    model_input.obs["modality"] = "dissociated"
    model_input.obs["specie"] = "human"
    model_input.obs["assay"] = "10x 3' transcription profiling"

    # The checkpoint ships a gene-expression tokenizer, not a text tokenizer;
    # instantiate that slow custom class directly to prevent Transformers from
    # attempting an inapplicable SentencePiece conversion.
    sys.path.insert(0, str(checkpoint))
    from tokenization_nicheformer import NicheformerTokenizer
    tokenizer = NicheformerTokenizer(
        vocab_file=str(checkpoint / "vocab.json"),
        max_length=1500,
        name_or_path=str(checkpoint),
    )
    encoded = tokenizer(model_input)
    model = AutoModelForMaskedLM.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True).cuda().eval()
    pieces = []
    with torch.no_grad():
        for start in range(0, prepared.n_obs, batch_size):
            stop = min(start + batch_size, prepared.n_obs)
            pieces.append(
                model.get_embeddings(
                    input_ids=encoded["input_ids"][start:stop].cuda(),
                    attention_mask=encoded["attention_mask"][start:stop].cuda(),
                ).float().cpu().numpy()
            )
    return np.concatenate(pieces).astype(np.float32), {
        "checkpoint": str(checkpoint / "model.safetensors"),
        "official_api": "transformers AutoTokenizer + NicheformerForMaskedLM.get_embeddings",
        "batch_size": batch_size,
        "model_vocabulary_size": int(len(target_genes)),
        "context_modality": "dissociated",
        "context_species": "human",
        "context_assay": "10x 3' transcription profiling",
        "context_assay_note": "closest checkpoint-native category; no DOGMA/Multiome token exists",
    }


def run_tahoe(prepared: ad.AnnData, batch_size: int) -> tuple[np.ndarray, dict]:
    import torch
    from omegaconf import OmegaConf as om
    from safetensors.torch import load_file
    import tahoe_x1.model.blocks as tahoe_blocks
    from tahoe_x1.model.model import ComposerTX
    from tahoe_x1.tasks.emb_extractor import get_batch_embeddings
    from tahoe_x1.tokenizer import GeneVocab

    checkpoint = CHECKPOINTS / "tahoe_x1_70m"
    model_config = om.load(checkpoint / "model_config.yml")
    collator_config = om.load(checkpoint / "collator_config.yml")
    vocab = GeneVocab.from_file(checkpoint / "vocab.json")
    # FlashAttention is only a computational kernel. The cluster build lacks
    # that optional extension, so use PyTorch SDPA with identical frozen weights.
    model_config["attn_config"]["attn_impl"] = "torch"
    model_config["attn_config"]["use_attn_mask"] = True
    # Tahoe's encoder unconditionally prepares FlashAttention unpadding
    # metadata even when the configured attention implementation is PyTorch.
    # The torch kernel does not consume this optional metadata, so bypass that
    # helper rather than requiring a different compiled attention backend.
    tahoe_blocks.gen_flash_attn_padding_info = lambda **_: None
    model_config["do_mlm"] = False
    model_config["return_gene_embeddings"] = False
    model = ComposerTX(model_config=model_config, collator_config=collator_config)
    model.load_state_dict(load_file(checkpoint / "model.safetensors"), strict=True)
    model.cuda().eval()

    gene_names = prepared.var["ensembl_id"].astype(str).to_numpy()
    gene_ids = np.asarray([vocab[g] if g in vocab else -1 for g in gene_names])
    keep = gene_ids >= 0
    model_input = prepared[:, keep].copy()
    latent = get_batch_embeddings(
        model_input,
        model.model,
        vocab,
        model_config,
        collator_config,
        gene_ids=gene_ids[keep],
        batch_size=batch_size,
        num_workers=4,
        prefetch_factor=4,
        max_length=1024,
    )
    return np.asarray(latent, dtype=np.float32), {
        "checkpoint": str(checkpoint / "model.safetensors"),
        "official_api": "tahoe_x1.tasks.emb_extractor.get_batch_embeddings",
        "batch_size": batch_size,
        "genes_matched": int(keep.sum()),
        "sequence_length": 1024,
        "attention_kernel": "torch SDPA (frozen weights; FlashAttention unavailable)",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=["cellplm", "nicheformer", "tahoe_x1"])
    parser.add_argument("--manifest-index", required=True, type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    np.random.seed(args.seed)
    row, prepared = adapter_for_method(args.method).prepare(args.manifest_index)
    output = representation_output_path(args.method, str(row["sample_id"]))
    if output.exists() and not args.overwrite:
        print(f"SKIP existing {output}")
        return
    started = time.time()
    if args.method == "cellplm":
        latent, native = run_cellplm(prepared, args.batch_size)
    elif args.method == "nicheformer":
        latent, native = run_nicheformer(prepared, args.batch_size)
    else:
        latent, native = run_tahoe(prepared, args.batch_size)
    elapsed = time.time() - started
    metadata = {
        **dict(prepared.uns["representation_preprocessing"]),
        **native,
        "method": args.method,
        "seed": int(args.seed),
        "deterministic_requested": True,
        "native_dimension": int(latent.shape[1]),
        "runtime_seconds": elapsed,
        "peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "python": platform.python_version(),
        "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
    }
    saved = save_representation(output, latent, prepared.obs_names.to_numpy(dtype=str), metadata)
    print(json.dumps({"status": "SUCCESS", "sample": row["sample_id"], **saved}, sort_keys=True))


if __name__ == "__main__":
    main()
