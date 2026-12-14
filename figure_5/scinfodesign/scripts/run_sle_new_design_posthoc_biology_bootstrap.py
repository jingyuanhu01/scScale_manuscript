#!/usr/bin/env python3
"""Add the original paired donor-stratified uncertainty to the post-hoc design."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from run_sle_step9_one_time_validation import BOOTSTRAPS, BOOTSTRAP_SEED, sha256
from sle_step9_validation_analysis import (
    EXPECTED, FULL, PRIMARY, endpoint_estimate, primary_biology_values,
    stratified_indices,
)


def endpoint_seed(endpoint: str) -> int:
    return int.from_bytes(hashlib.blake2b(endpoint.encode(), digest_size=4).digest(), "big")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", required=True, type=Path)
    args = parser.parse_args()
    if (args.outdir / "STEP9_STATUS.txt").read_text().strip() not in {
        "POSTHOC_NEW_DESIGN_EVALUATION_COMPLETE", "RETROSPECTIVE_256_EVALUATION_COMPLETE"
    }:
        raise RuntimeError("post-hoc new-design evaluation is incomplete")
    all_bio = pd.read_csv(args.outdir / "DONOR_BIOLOGY_SUMMARIES.csv", dtype={"donor_id": str})
    donor_bio = {
        dataset: frame.sort_values("donor_id").reset_index(drop=True)
        for dataset, frame in all_bio.groupby("dataset_id", observed=True)
    }
    target = donor_bio[PRIMARY][
        ["donor_id", "disease", "ancestry", "sex", "age", "cohort_fraction_1", "cohort_fraction_2", "cohort_fraction_3"]
    ].copy()
    rows = []
    for endpoint in EXPECTED:
        primary_values = primary_biology_values(PRIMARY, donor_bio)[endpoint]
        full_values = primary_biology_values(FULL, donor_bio)[endpoint]
        selected_boot, full_boot = [], []
        for index in stratified_indices(target, BOOTSTRAPS, BOOTSTRAP_SEED + endpoint_seed(endpoint)):
            sub = target.iloc[index].reset_index(drop=True)
            pv = tuple(np.asarray(x)[index] if position < 2 else x for position, x in enumerate(primary_values))
            fv = tuple(np.asarray(x)[index] if position < 2 else x for position, x in enumerate(full_values))
            selected_boot.append(endpoint_estimate(endpoint, pv, sub)[1])
            full_boot.append(endpoint_estimate(endpoint, fv, sub)[1])
        selected_boot = np.asarray(selected_boot, float)
        full_boot = np.asarray(full_boot, float)
        derived = {
            "selected": selected_boot,
            "full": full_boot,
            "difference": selected_boot - full_boot,
            "ratio": np.divide(selected_boot, full_boot, out=np.full_like(selected_boot, np.nan), where=np.abs(full_boot) > 1e-12),
        }
        row = {"endpoint_id": endpoint, "valid_bootstraps": int(np.isfinite(derived["difference"]).sum())}
        for name, values in derived.items():
            valid = values[np.isfinite(values)]
            q = np.quantile(valid, [0.025, 0.5, 0.975]) if len(valid) else [np.nan] * 3
            row.update({f"{name}_q025": q[0], f"{name}_median": q[1], f"{name}_q975": q[2]})
        rows.append(row)
        print(f"bootstrap {endpoint}: {row['valid_bootstraps']}/{BOOTSTRAPS}", flush=True)
    boot = pd.DataFrame(rows)
    boot.to_csv(args.outdir / "BIOLOGICAL_SENTINEL_DONOR_BOOTSTRAP.csv", index=False)
    preservation = pd.read_csv(args.outdir / "BIOLOGICAL_PRESERVATION_SUMMARY.csv")
    preservation = preservation.merge(boot, on="endpoint_id", how="left", validate="one_to_one")
    preservation.to_csv(args.outdir / "BIOLOGICAL_PRESERVATION_WITH_BOOTSTRAP.csv", index=False)
    files = sorted(path for path in args.outdir.iterdir() if path.is_file() and path.name != "CHECKSUMS.sha256")
    with (args.outdir / "CHECKSUMS.sha256").open("w") as handle:
        for path in files:
            handle.write(f"{sha256(path)}  {path.name}\n")


if __name__ == "__main__":
    main()
