#!/usr/bin/env python
"""Run STATE, scPRINT-2, or TranscriptFormer through official CLIs."""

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

PIPELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE / "src"))
from dogma_repr.adapters import adapter_for_method  # noqa: E402
from dogma_repr.io import representation_output_path  # noqa: E402
from dogma_repr.representations import DEFAULT_SEED, save_representation  # noqa: E402

PROJECT = Path(os.environ["SCSCALE_PROJECT"])
STORE = PROJECT / "singlecell_representation_models"
CHECKPOINTS = STORE / "checkpoints"


def run(command: list[str], cwd: Path | None = None) -> None:
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=cwd)


def state(prepared: ad.AnnData, work: Path, batch_size: int) -> tuple[np.ndarray, np.ndarray, dict]:
    env = STORE / "environments/foundation-state-py311"
    ckpt_dir = CHECKPOINTS / "state_se600m"
    checkpoint = ckpt_dir / "se600m_epoch16.ckpt"
    protein = ckpt_dir / "protein_embeddings.pt"
    input_path, output_path = work / "raw.h5ad", work / "state.npy"
    # STATE's sentence sampler applies torch.softmax directly to expression
    # values and therefore requires floating-point counts. This is a lossless
    # dtype conversion: the raw UMI values themselves are unchanged.
    model_input = prepared.copy()
    model_input.X = model_input.X.astype(np.float32)
    model_input.write_h5ad(input_path, compression="lzf")
    run([
        str(env / "bin/state"), "emb", "transform",
        "--checkpoint", str(checkpoint),
        "--protein-embeddings", str(protein),
        "--input", str(input_path),
        "--output", str(output_path),
        "--batch-size", str(batch_size),
    ])
    return np.load(output_path), prepared.obs_names.to_numpy(dtype=str), {
        "checkpoint": str(checkpoint),
        "official_entry_point": "state emb transform",
        "batch_size": batch_size,
        "input_count_dtype": "float32_lossless_cast",
    }


def scprint2(prepared: ad.AnnData, work: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    env = STORE / "environments/foundation-scprint2-py311"
    checkpoint = CHECKPOINTS / "scprint2/small-v2.ckpt"
    input_path, output_base = work / "raw.h5ad", work / "scprint2"
    model_input = prepared.copy()
    # scdataloader intentionally replaces obs_names with random UUIDs during
    # preprocessing. Carry the canonical identity as metadata through native
    # cell filtering so the retained rows can be mapped back exactly.
    model_input.obs["dogma_cell_id"] = model_input.obs_names.astype(str)
    model_input.var["gene_symbol"] = model_input.var_names.astype(str)
    model_input.write_h5ad(input_path, compression="lzf")
    run([
        str(env / "bin/python"), str(PIPELINE / "scripts/scprint2_benchmark_cli.py"), "embed",
        "--adata", str(input_path),
        "--ckpt_path", str(checkpoint),
        "--species", "NCBITaxon:9606",
        "--is_symbol", "true",
        "--output_filename", str(output_base),
    ], cwd=work)
    output = ad.read_h5ad(str(output_base) + "_embedded.h5ad", backed="r")
    if "scprint_emb" not in output.obsm:
        raise KeyError(f"scPRINT-2 output keys are {list(output.obsm.keys())}, expected scprint_emb")
    latent = np.asarray(output.obsm["scprint_emb"], dtype=np.float32)
    if "dogma_cell_id" not in output.obs:
        raise KeyError(
            "scPRINT-2 dropped dogma_cell_id while replacing obs_names with UUIDs; "
            f"output obs keys are {list(output.obs.columns)}"
        )
    cells = output.obs["dogma_cell_id"].to_numpy(dtype=str)
    output.file.close()
    return latent, cells, {
        "checkpoint": str(checkpoint),
        "official_entry_point": "scprint2 embed",
        "native_obsm_key": "scprint_emb",
        "species": "NCBITaxon:9606",
        "input_gene_identifier": "gene symbol",
    }


def transcriptformer(prepared: ad.AnnData, work: Path, batch_size: int) -> tuple[np.ndarray, np.ndarray, dict]:
    env = STORE / "environments/foundation-transcriptformer-py311"
    checkpoint = CHECKPOINTS / "transcriptformer/tf_sapiens"
    input_path, output_dir = work / "raw.h5ad", work / "transcriptformer"
    model_input = prepared.copy()
    # TF-Sapiens conditions on its frozen assay vocabulary, which includes an
    # exact 10x multiome token appropriate for the DOGMA RNA modality.
    model_input.obs["assay"] = "10x multiome"
    # TranscriptFormer builds a fresh AnnData with a RangeIndex. Preserve an
    # explicit stable key through its `obs_keys=all` inference path so the
    # returned rows can be audited and restored to canonical DOGMA order.
    model_input.obs["dogma_cell_id"] = model_input.obs_names.astype(str)
    model_input.write_h5ad(input_path, compression="lzf")
    run([
        str(env / "bin/transcriptformer"), "inference",
        "--checkpoint-path", str(checkpoint),
        "--data-file", str(input_path),
        "--output-path", str(output_dir),
        "--output-filename", "embeddings.h5ad",
        "--batch-size", str(batch_size),
        "--gene-col-name", "ensembl_id",
        "--emb-type", "cell",
        "--num-gpus", "1",
        "--oom-dataloader",
        "--n-data-workers", "4",
    ])
    output = ad.read_h5ad(output_dir / "embeddings.h5ad", backed="r")
    latent = np.asarray(output.obsm["embeddings"], dtype=np.float32)
    if "dogma_cell_id" not in output.obs:
        raise KeyError("TranscriptFormer output did not retain dogma_cell_id")
    cells = output.obs["dogma_cell_id"].to_numpy(dtype=str)
    output.file.close()
    return latent, cells, {
        "checkpoint": str(checkpoint / "model_weights.pt"),
        "official_entry_point": "transcriptformer inference",
        "native_obsm_key": "embeddings",
        "batch_size": batch_size,
        "embedding_layer": -1,
        "embedding_type": "cell",
        "context_assay": "10x multiome",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["state", "scprint2", "transcriptformer"], required=True)
    parser.add_argument("--manifest-index", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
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
    local_root = Path(os.environ.get("SLURM_TMPDIR", os.environ.get("TMPDIR", "/tmp")))
    with tempfile.TemporaryDirectory(prefix=f"dogma_{args.method}_", dir=local_root) as temporary:
        if args.method == "state":
            latent, cells, native = state(prepared, Path(temporary), args.batch_size)
        elif args.method == "scprint2":
            latent, cells, native = scprint2(prepared, Path(temporary))
        else:
            latent, cells, native = transcriptformer(prepared, Path(temporary), args.batch_size)
    canonical = prepared.obs_names.to_numpy(dtype=str)
    positions = {cell: i for i, cell in enumerate(canonical)}
    duplicate_count = len(cells) - len(set(cells))
    unknown = [cell for cell in cells if cell not in positions]
    if duplicate_count or unknown:
        raise ValueError(
            "Native output contains duplicate or unrecognized cells: "
            f"duplicates={duplicate_count}, unknown={len(unknown)}, "
            f"unknown_examples={unknown[:10]}, native_examples={cells[:10].tolist()}, "
            f"canonical_examples={canonical[:10].tolist()}"
        )
    order = np.argsort([positions[cell] for cell in cells])
    latent, cells = np.asarray(latent, dtype=np.float32)[order], cells[order]
    elapsed = time.time() - started
    metadata = {
        **dict(prepared.uns["representation_preprocessing"]), **native,
        "method": args.method, "seed": int(args.seed), "deterministic_requested": True,
        "native_dimension": int(latent.shape[1]),
        "native_cell_filtering_retained": int(len(cells)),
        "native_cell_filtering_excluded": int(len(canonical) - len(cells)),
        "runtime_seconds": elapsed,
        "peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "python": platform.python_version(), "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
    }
    saved = save_representation(output, latent, cells, metadata)
    print(json.dumps({"status": "SUCCESS", "sample": row["sample_id"], **saved}, sort_keys=True))


if __name__ == "__main__":
    main()
