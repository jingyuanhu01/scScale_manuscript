#!/usr/bin/env python3
"""Aggregate pilot pathway recovery probabilities against the full reference."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config) as handle:
        config = json.load(handle)
    work = Path(config["work_dir"])
    frames = []
    for task_id in range(int(config["n_trajectories"]) + 1):
        path = work / "results/tasks" / f"task_{task_id:02d}_fgsea.csv.gz"
        if not path.exists():
            raise FileNotFoundError(path)
        frames.append(pd.read_csv(path))
    results = pd.concat(frames, ignore_index=True)

    alpha = float(config["detection_fdr"])
    reference = results.loc[results["task_id"].eq(0)].copy()
    reference["reference_detected"] = reference["padj"].le(alpha)
    reference = reference.rename(columns={"NES": "reference_NES", "padj": "reference_padj", "pval": "reference_pval"})
    reference = reference[["target_id", "lineage", "stage", "baseline_stage", "pathway", "reference_NES", "reference_padj", "reference_pval", "reference_detected"]]
    reference.to_csv(work / "results/summary/full_reference_pathways.csv", index=False)

    query = results.loc[results["task_id"].gt(0)].merge(
        reference,
        on=["target_id", "lineage", "stage", "baseline_stage", "pathway"],
        how="left",
        validate="many_to_one",
    )
    query["same_direction"] = np.sign(query["NES"]) == np.sign(query["reference_NES"])
    query["detected"] = query["reference_detected"] & query["padj"].le(alpha) & query["same_direction"]
    query.to_csv(work / "results/summary/pathway_calls.csv.gz", index=False, compression="gzip")

    keys = ["fraction", "target_median_umi", "target_id", "lineage", "stage", "baseline_stage", "pathway"]
    rows = []
    for key, frame in query.groupby(keys, sort=False):
        k = int(frame["detected"].sum())
        n = int(len(frame))
        low, high = wilson(k, n)
        rows.append({
            **dict(zip(keys, key)),
            "n_replicates": n,
            "n_detected": k,
            "detection_probability": k / n,
            "ci_low": low,
            "ci_high": high,
            "reference_NES": float(frame["reference_NES"].iloc[0]),
            "reference_padj": float(frame["reference_padj"].iloc[0]),
            "reference_detected": bool(frame["reference_detected"].iloc[0]),
        })
    curves = pd.DataFrame(rows)
    curves.to_csv(work / "results/summary/pathway_detection_probabilities.csv", index=False)
    print(f"reference-positive targets: {int(reference.reference_detected.sum())}")
    print(f"reference-positive unique pathways: {reference.loc[reference.reference_detected, 'pathway'].nunique()}")
    print(f"wrote {len(curves):,} pathway-depth rows")


if __name__ == "__main__":
    main()
