#!/usr/bin/env python3
"""Aggregate version 01 pathway detection probabilities against the full reference."""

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
    output = Path(config["output_dir"])
    frames = []
    for task_id in range(int(config["n_trajectories"]) + 1):
        path = output / "tasks" / f"task_{task_id:02d}_fgsea.csv.gz"
        if not path.exists():
            raise FileNotFoundError(path)
        frames.append(pd.read_csv(path))
    results = pd.concat(frames, ignore_index=True)

    alpha = float(config["detection_fdr"])
    reference = results.loc[results["task_id"].eq(0)].copy()
    reference["reference_detected"] = reference["padj"].le(alpha)
    reference = reference.rename(columns={"NES": "reference_NES", "padj": "reference_padj", "pval": "reference_pval"})
    reference = reference[["target_id", "lineage", "stage", "baseline_stage", "pathway", "reference_NES", "reference_padj", "reference_pval", "reference_detected"]]
    reference.to_csv(output / "summary/full_reference_pathways.csv", index=False)

    observed = results.loc[results["task_id"].gt(0)].merge(
        reference,
        on=["target_id", "lineage", "stage", "baseline_stage", "pathway"],
        how="left",
        validate="many_to_one",
    )
    observed["tested"] = True

    # fgsea omits a pathway when too few of its genes survive expression
    # filtering. Those missing pathway/replicate/depth combinations are valid
    # non-detections, not missing trials, so explicitly complete the grid.
    # Build the depth grid from the requested configuration rather than from
    # returned fgsea rows. At very low depth, fgsea can omit every pathway;
    # those depths must still remain in the grid as explicit non-detections.
    with open(Path(config["work_dir"]) / "work" / "audit.json") as handle:
        audit = json.load(handle)
    depth_lookup = pd.DataFrame({"fraction": sorted(map(float, config["fractions"]))})
    depth_lookup["target_median_umi"] = (
        depth_lookup["fraction"] * float(audit["median_total_umi_per_cell"])
    )
    task_depth = pd.MultiIndex.from_product(
        [range(1, int(config["n_trajectories"]) + 1), depth_lookup["fraction"]],
        names=["task_id", "fraction"],
    ).to_frame(index=False).merge(depth_lookup, on="fraction", how="left", validate="many_to_one")
    reference_keys = reference.copy()
    reference_keys["_join"] = 1
    task_depth["_join"] = 1
    expected = reference_keys.merge(task_depth, on="_join", how="inner").drop(columns="_join")

    observed_values = observed[[
        "task_id", "replicate", "fraction", "target_id", "pathway",
        "pval", "padj", "ES", "NES", "size", "leadingEdge", "n_matched_donors", "tested",
    ]]
    query = expected.merge(
        observed_values,
        on=["task_id", "fraction", "target_id", "pathway"],
        how="left",
        validate="one_to_one",
    )
    query["replicate"] = query["replicate"].fillna(query["task_id"]).astype(int)
    query["tested"] = query["tested"].fillna(False).astype(bool)
    query["same_direction"] = query["tested"] & (np.sign(query["NES"]) == np.sign(query["reference_NES"]))
    query["detected"] = query["reference_detected"] & query["tested"] & query["padj"].le(alpha) & query["same_direction"]
    query.to_csv(output / "summary/pathway_calls.csv.gz", index=False, compression="gzip")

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
    curves.to_csv(output / "summary/pathway_detection_probabilities.csv", index=False)
    print(f"reference-positive targets: {int(reference.reference_detected.sum())}")
    print(f"reference-positive unique pathways: {reference.loc[reference.reference_detected, 'pathway'].nunique()}")
    print(f"wrote {len(curves):,} pathway-depth rows")


if __name__ == "__main__":
    main()
