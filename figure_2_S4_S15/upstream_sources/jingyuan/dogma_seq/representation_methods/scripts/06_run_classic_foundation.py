#!/usr/bin/env python
"""Run UCE or scFoundation through the authors' inference entry points.

The benchmark deliberately supplies raw counts and identifiers.  Vocabulary
mapping, normalization, tokenization, and pooling remain checkpoint-native.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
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
MODEL_STORE = PROJECT / "singlecell_representation_models"
SOURCES = MODEL_STORE / "sources"
CHECKPOINTS = MODEL_STORE / "checkpoints"


def run_checked(command: list[str], cwd: Path) -> None:
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def run_uce(prepared: ad.AnnData, work: Path, batch_size: int) -> tuple[np.ndarray, np.ndarray, dict]:
    source = SOURCES / "uce"
    model_files = CHECKPOINTS / "uce/model_files"
    input_path = work / "dogma_raw.h5ad"
    # UCE inspects var_names and may filter cells/genes in its native pipeline.
    prepared.write_h5ad(input_path, compression="lzf")
    output_dir = work / "uce_output"
    output_dir.mkdir()
    run_checked(
        [
            sys.executable,
            "eval_single_anndata.py",
            "--adata_path", str(input_path),
            "--dir", str(output_dir) + "/",
            "--species", "human",
            "--model_loc", str(model_files / "4layer_model.torch"),
            "--batch_size", str(batch_size),
            "--spec_chrom_csv_path", str(model_files / "species_chrom.csv"),
            "--token_file", str(model_files / "all_tokens.torch"),
            "--protein_embeddings_dir", str(model_files / "protein_embeddings"),
            "--offset_pkl_path", str(model_files / "species_offsets.pkl"),
        ],
        cwd=source,
    )
    candidates = sorted(output_dir.glob("*_uce_adata.h5ad"))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one UCE output, found {candidates}")
    result = ad.read_h5ad(candidates[0], backed="r")
    if "X_uce" not in result.obsm:
        raise KeyError("Official UCE output lacks obsm['X_uce']")
    latent = np.asarray(result.obsm["X_uce"], dtype=np.float32)
    cells = result.obs_names.to_numpy(dtype=str)
    result.file.close()
    return latent, cells, {
        "official_entry_point": str(source / "eval_single_anndata.py"),
        "checkpoint": str(model_files / "4layer_model.torch"),
        "native_obsm_key": "X_uce",
        "batch_size": batch_size,
        "official_species": "human",
    }


def run_scfoundation(prepared: ad.AnnData, work: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    source = SOURCES / "scfoundation"
    checkpoint = CHECKPOINTS / "scfoundation/models.ckpt"
    runtime = work / "scfoundation_runtime"
    runtime.mkdir()
    (runtime / "OS_scRNA_gene_index.19264.tsv").symlink_to(source / "OS_scRNA_gene_index.19264.tsv")
    (runtime / "models").mkdir()
    (runtime / "models/models.ckpt").symlink_to(checkpoint)
    input_path = work / "dogma_raw.h5ad"
    output_dir = work / "scfoundation_output"
    output_dir.mkdir()
    # The authors' script aligns inputs only when n_vars < 19,264; DOGMA has
    # more genes, so perform the same documented select-and-zero-pad operation
    # explicitly to avoid passing a 36,601-gene tensor to a 19,264-gene model.
    gene_table = pd.read_csv(source / "OS_scRNA_gene_index.19264.tsv", sep="\t")
    model_genes = gene_table["gene_name"].astype(str).to_numpy()
    target_position = {gene: i for i, gene in enumerate(model_genes)}
    source_to_target = np.asarray([target_position.get(str(gene), -1) for gene in prepared.var_names], dtype=np.int64)
    counts = prepared.X.tocoo() if sp.issparse(prepared.X) else sp.coo_matrix(prepared.X)
    keep = source_to_target[counts.col] >= 0
    aligned = sp.coo_matrix(
        (counts.data[keep], (counts.row[keep], source_to_target[counts.col[keep]])),
        shape=(prepared.n_obs, len(model_genes)),
    ).tocsr()
    # The official `pool_type=all` implementation reduces over gene tokens and
    # crashes for ultra-thin cells with fewer than two in-vocabulary nonzeros.
    # Treat those cells as outside the model's representable input domain.
    retained = aligned.getnnz(axis=1) >= 2
    aligned = aligned[retained]
    native_cells = prepared.obs_names.to_numpy(dtype=str)[retained]
    aligned_adata = ad.AnnData(
        X=aligned,
        obs=prepared.obs.iloc[np.flatnonzero(retained)].copy(),
        var=pd.DataFrame(index=model_genes),
    )
    aligned_adata.write_h5ad(input_path, compression="lzf")
    task_name = "dogma"
    run_checked(
        [
            sys.executable,
            str(source / "model/get_embedding.py"),
            "--task_name", task_name,
            "--input_type", "singlecell",
            "--output_type", "cell",
            "--pool_type", "all",
            "--tgthighres", "t4",
            "--data_path", str(input_path),
            "--save_path", str(output_dir),
            "--pre_normalized", "F",
            "--version", "ce",
            "--ckpt_name", "pretrained",
        ],
        cwd=runtime,
    )
    candidates = sorted(output_dir.glob("*.npy"))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one scFoundation output, found {candidates}")
    latent = np.load(candidates[0], allow_pickle=False)
    if latent.ndim == 1:
        latent = latent[None, :]
    return np.asarray(latent, dtype=np.float32), native_cells, {
        "official_entry_point": str(source / "model/get_embedding.py"),
        "checkpoint": str(checkpoint),
        "pool_type": "all",
        "target_high_resolution": "t4",
        "pre_normalized": "F",
        "checkpoint_key": "cell",
        "model_vocabulary_size": int(len(model_genes)),
        "input_genes_matched": int(np.count_nonzero(source_to_target >= 0)),
        "cells_excluded_after_model_vocabulary_alignment": int(np.count_nonzero(~retained)),
        "minimum_in_vocabulary_expressed_genes": 2,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=["uce", "scfoundation"])
    parser.add_argument("--manifest-index", required=True, type=int)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    np.random.seed(args.seed)
    row, prepared = adapter_for_method(args.method).prepare(args.manifest_index)
    output = representation_output_path(args.method, str(row["sample_id"]))
    if output.exists() and not args.overwrite:
        print(f"SKIP existing {output}")
        return

    started = time.time()
    local_root = Path(os.environ.get("SLURM_TMPDIR", os.environ.get("TMPDIR", "/tmp")))
    with tempfile.TemporaryDirectory(prefix=f"dogma_{args.method}_", dir=local_root) as temporary:
        if args.method == "uce":
            latent, cells, native = run_uce(prepared, Path(temporary), args.batch_size)
        else:
            latent, cells, native = run_scfoundation(prepared, Path(temporary))
    elapsed = time.time() - started

    canonical = prepared.obs_names.to_numpy(dtype=str)
    positions = {cell: i for i, cell in enumerate(canonical)}
    if len(set(cells)) != len(cells) or any(cell not in positions for cell in cells):
        raise ValueError("Native output contains duplicate or unrecognized cell identifiers")
    order = np.argsort([positions[cell] for cell in cells])
    latent, cells = latent[order], cells[order]
    metadata = {
        **dict(prepared.uns["representation_preprocessing"]),
        **native,
        "method": args.method,
        "seed": int(args.seed),
        "deterministic_requested": True,
        "native_dimension": int(latent.shape[1]),
        "native_cell_filtering_retained": int(len(cells)),
        "native_cell_filtering_excluded": int(len(canonical) - len(cells)),
        "runtime_seconds": elapsed,
        "peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "python": platform.python_version(),
        "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
    }
    saved = save_representation(output, latent, cells, metadata)
    print(json.dumps({"status": "SUCCESS", "sample": row["sample_id"], **saved}, sort_keys=True))


if __name__ == "__main__":
    main()
