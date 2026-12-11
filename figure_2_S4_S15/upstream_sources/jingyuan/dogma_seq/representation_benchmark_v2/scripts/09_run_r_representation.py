#!/usr/bin/env python
"""Run one R-native representation method on one DOGMA manifest row."""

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

import numpy as np
from scipy.io import mmwrite

PIPELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE / "src"))
from dogma_repr.adapters import adapter_for_method  # noqa: E402
from dogma_repr.io import representation_output_path  # noqa: E402
from dogma_repr.representations import DEFAULT_SEED, save_representation  # noqa: E402

PROJECT = Path(os.environ["SCSCALE_PROJECT"])
R_PREFIX = PROJECT / "singlecell_representation_models/environments/nonfoundation-r44"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["glmpca", "zinbwave", "scdha"], required=True)
    parser.add_argument("--manifest-index", type=int, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    row, prepared = adapter_for_method(args.method).prepare(args.manifest_index)
    fit_prepared = prepared
    if args.method == "zinbwave":
        # Eligibility is initially defined on all genes. A deeply thinned cell
        # can nevertheless become all-zero after ZINB-WaVE's 2k-HVG selection,
        # and the model explicitly rejects such samples. Retain the native,
        # auditable subset instead of failing the complete matrix.
        positive_after_hvg = np.asarray(prepared.X.sum(axis=1)).ravel() > 0
        if not np.any(positive_after_hvg):
            raise ValueError("ZINB-WaVE has no positive-count cells after HVG selection")
        fit_prepared = prepared[positive_after_hvg].copy()
    output = representation_output_path(args.method, str(row["sample_id"]))
    if output.exists() and not args.overwrite:
        print(f"SKIP existing {output}")
        return

    started = time.time()
    local_root = Path(os.environ.get("SLURM_TMPDIR", os.environ.get("TMPDIR", "/tmp")))
    with tempfile.TemporaryDirectory(prefix=f"dogma_{args.method}_", dir=local_root) as temporary:
        work = Path(temporary)
        mmwrite(work / "matrix.mtx", fit_prepared.X)
        r_command = os.environ.get("DOGMA_R_COMMAND")
        command = r_command.split() if r_command else [str(R_PREFIX / "bin/Rscript")]
        subprocess.run(command + [
            str(PIPELINE / "scripts/run_r_representation.R"),
            args.method, str(work / "matrix.mtx"), str(work / "latent.tsv"),
            str(args.seed),
        ], check=True)
        latent = np.loadtxt(work / "latent.tsv", delimiter="\t", dtype=np.float32, ndmin=2)

    if latent.shape[0] != fit_prepared.n_obs:
        raise ValueError(f"R output has {latent.shape[0]} rows; expected {fit_prepared.n_obs}")
    metadata = {
        **dict(prepared.uns["representation_preprocessing"]),
        "method": args.method, "seed": int(args.seed),
        "deterministic_requested": True, "native_dimension": int(latent.shape[1]),
        "native_cell_filtering_retained": int(fit_prepared.n_obs),
        "native_cell_filtering_excluded": int(prepared.n_obs - fit_prepared.n_obs),
        "runtime_seconds": time.time() - started,
        "peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "python": platform.python_version(), "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
        "official_r_entry_point": {"glmpca": "glmpca::glmpca", "zinbwave": "zinbwave::zinbwave", "scdha": "scDHA::scDHA"}[args.method],
    }
    saved = save_representation(output, latent, fit_prepared.obs_names.to_numpy(dtype=str), metadata)
    print(json.dumps({"status": "SUCCESS", "sample": row["sample_id"], **saved}, sort_keys=True))


if __name__ == "__main__":
    main()
