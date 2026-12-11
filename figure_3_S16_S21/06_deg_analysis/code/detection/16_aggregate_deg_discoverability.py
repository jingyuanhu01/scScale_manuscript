#!/usr/bin/env python3
"""Aggregate reference-DEG rediscovery calls across thinning trajectories."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


def main(config_path: str) -> None:
    config = json.loads(Path(config_path).read_text())
    output = Path(config["output_dir"])
    audit = json.loads((Path(config["work_dir"]) / "work/audit.json").read_text())
    reference = pd.read_csv(output / "reference/16_full_depth_reference_degs.csv.gz")
    key = ["target_id", "gene", "fraction", "target_global_mi", "target_median_umi"]
    pieces = []
    for task_id in range(1, int(config["n_trajectories"]) + 1):
        task_dir = output / "tasks" / f"replicate_{task_id:02d}"
        paths = sorted(task_dir.glob("mi_*_deg_calls.csv.gz"))
        if len(paths) != len(config["target_global_mi"]):
            raise RuntimeError(
                f"Replicate {task_id} has {len(paths)} MI files; expected {len(config['target_global_mi'])}"
            )
        for path in paths:
            frame = pd.read_csv(
                path,
                usecols=[
                    "target_id", "gene", "fraction", "target_global_mi", "target_median_umi",
                    "tested_at_depth", "direction_concordant", "detected",
                ],
            )
            pieces.append(
                frame.groupby(key, as_index=False).agg(
                    n_replicates=("detected", "size"),
                    n_tested=("tested_at_depth", "sum"),
                    n_direction_concordant=("direction_concordant", "sum"),
                    n_detected=("detected", "sum"),
                )
            )
    pooled = pd.concat(pieces, ignore_index=True)
    summary = pooled.groupby(key, as_index=False).agg(
        n_replicates=("n_replicates", "sum"),
        n_tested=("n_tested", "sum"),
        n_direction_concordant=("n_direction_concordant", "sum"),
        n_detected=("n_detected", "sum"),
    )
    summary["detection_probability"] = summary["n_detected"] / summary["n_replicates"]
    reference_fields = reference[[
        "target_id", "lineage", "stage", "baseline_stage", "n_matched_donors",
        "gene", "logFC", "AveExpr", "t", "PValue", "FDR", "B",
    ]].rename(columns={
        "n_matched_donors": "reference_n_matched_donors",
        "logFC": "reference_logFC", "AveExpr": "reference_AveExpr", "t": "reference_t",
        "PValue": "reference_PValue", "FDR": "reference_FDR", "B": "reference_B",
    })
    summary = summary.merge(reference_fields, on=["target_id", "gene"], how="left", validate="many_to_one")

    full = reference_fields.copy()
    full["fraction"] = 1.0
    full["target_global_mi"] = float(config["full_depth_global_mi"])
    full["target_median_umi"] = float(audit["median_total_umi_per_cell"])
    full["n_replicates"] = 1
    full["n_tested"] = 1
    full["n_direction_concordant"] = 1
    full["n_detected"] = 1
    full["detection_probability"] = 1.0
    summary = pd.concat([summary, full], ignore_index=True, sort=False)
    summary = summary.sort_values(["lineage", "stage", "gene", "target_global_mi"])
    summary.to_csv(
        output / "summary/16_gene_detection_probabilities.csv.gz", index=False, compression="gzip"
    )

    contrast = summary.groupby(
        [
            "target_id", "lineage", "stage", "baseline_stage", "fraction",
            "target_global_mi", "target_median_umi",
        ], as_index=False
    ).agg(
        n_reference_degs=("gene", "size"),
        mean_gene_detection_probability=("detection_probability", "mean"),
        median_gene_detection_probability=("detection_probability", "median"),
        n_genes_probability_ge_50=("detection_probability", lambda x: int((x >= 0.5).sum())),
        n_genes_probability_ge_90=("detection_probability", lambda x: int((x >= 0.9).sum())),
    )
    contrast.to_csv(output / "summary/16_contrast_deg_recovery_summary.csv", index=False)
    print(f"wrote {len(summary):,} gene-depth summaries for {summary.gene.nunique():,} unique genes")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: 16_aggregate_deg_discoverability.py CONFIG")
    main(sys.argv[1])
