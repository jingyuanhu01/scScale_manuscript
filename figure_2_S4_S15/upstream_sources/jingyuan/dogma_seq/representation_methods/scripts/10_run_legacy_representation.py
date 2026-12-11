#!/usr/bin/env python
"""Prepare data in the modern environment and invoke a pinned legacy worker."""

from __future__ import annotations

import argparse, json, os, platform, resource, subprocess, sys, tempfile, time
from pathlib import Path
import os
import numpy as np
import scipy.sparse as sp

PIPELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE / "src"))
from dogma_repr.adapters import adapter_for_method  # noqa: E402
from dogma_repr.io import representation_output_path  # noqa: E402
from dogma_repr.representations import DEFAULT_SEED, save_representation  # noqa: E402

PROJECT = Path(os.environ["SCSCALE_PROJECT"])
STORE = PROJECT / "singlecell_representation_models"
ENVIRONMENTS = {
    "dca": "concerto-dca-tf24", "concerto": "concerto-dca-tf24",
    "scscope": "legacy-tf115", "saucie": "legacy-tf115",
    "graph_sc": "graphsc-py38",
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=sorted(ENVIRONMENTS), required=True)
    ap.add_argument("--manifest-index", type=int, required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    row, prepared = adapter_for_method(args.method).prepare(args.manifest_index)
    output = representation_output_path(args.method, str(row["sample_id"]))
    if output.exists() and not args.overwrite:
        print(f"SKIP existing {output}"); return
    started = time.time()
    local_root = Path(os.environ.get("SLURM_TMPDIR", os.environ.get("TMPDIR", "/tmp")))
    with tempfile.TemporaryDirectory(prefix=f"dogma_{args.method}_", dir=local_root) as td:
        work = Path(td)
        sp.save_npz(work / "matrix.npz", sp.csr_matrix(prepared.X, dtype=np.float32))
        np.save(work / "cells.npy", prepared.obs_names.to_numpy(dtype=str))
        python = STORE / "environments" / ENVIRONMENTS[args.method] / "bin/python"
        subprocess.run([
            str(python), str(PIPELINE / "scripts/legacy_representation_worker.py"),
            args.method, str(work), str(args.seed),
        ], check=True)
        latent = np.load(work / "latent.npy").astype(np.float32)
        cells = np.load(work / "output_cells.npy", allow_pickle=False).astype(str)
    canonical = prepared.obs_names.to_numpy(dtype=str)
    positions = {cell: i for i, cell in enumerate(canonical)}
    if len(cells) != len(set(cells)) or any(c not in positions for c in cells):
        raise ValueError("legacy worker returned duplicate or unrecognized cells")
    order = np.argsort([positions[c] for c in cells])
    latent, cells = latent[order], cells[order]
    metadata = {
        **dict(prepared.uns["representation_preprocessing"]), "method": args.method,
        "seed": args.seed, "deterministic_requested": True,
        "native_dimension": int(latent.shape[1]),
        "native_cell_filtering_retained": len(cells),
        "native_cell_filtering_excluded": len(canonical) - len(cells),
        "runtime_seconds": time.time() - started,
        "peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "python": platform.python_version(), "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
        "legacy_environment": ENVIRONMENTS[args.method],
    }
    saved = save_representation(output, latent, cells, metadata)
    print(json.dumps({"status": "SUCCESS", "sample": row["sample_id"], **saved}, sort_keys=True))

if __name__ == "__main__": main()
