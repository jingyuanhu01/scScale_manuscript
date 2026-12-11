#!/usr/bin/env python3
"""Build participant, biological-sample, group, and feature manifests."""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def collapse(series: pd.Series) -> str:
    values = sorted({str(value) for value in series.dropna().unique()})
    return " | ".join(values)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(args.input, backed="r")
    obs = adata.obs.copy()

    required = [
        "COMBAT_ID",
        "scRNASeq_sample_ID",
        "COMBAT_participant_timepoint_ID",
        "Source",
        "DiseaseClassification",
        "Institute",
        "Pool_ID",
        "Channel_ID",
    ]
    missing = [column for column in required if column not in obs.columns]
    if missing:
        raise ValueError(f"Missing required metadata columns: {missing}")

    sample_rows = []
    for sample_id, frame in obs.groupby("scRNASeq_sample_ID", observed=True, sort=True):
        donors = frame["COMBAT_ID"].dropna().unique()
        timepoint_ids = frame["COMBAT_participant_timepoint_ID"].dropna().unique()
        if len(donors) != 1:
            raise ValueError(f"Sample {sample_id} maps to {len(donors)} COMBAT_ID values")
        if len(timepoint_ids) != 1:
            raise ValueError(
                f"Sample {sample_id} maps to {len(timepoint_ids)} participant-timepoint IDs"
            )
        sample_rows.append(
            {
                "sample_id": str(sample_id),
                "participant_id": str(donors[0]),
                "participant_timepoint_id": str(timepoint_ids[0]),
                "cells": int(len(frame)),
                "source": collapse(frame["Source"]),
                "disease_classification": collapse(frame["DiseaseClassification"]),
                "institute": collapse(frame["Institute"]),
                "pool_id": collapse(frame["Pool_ID"]),
                "n_channels": int(frame["Channel_ID"].nunique()),
                "channel_ids": collapse(frame["Channel_ID"]),
                "median_rna_umi": float(frame["QC_total_UMI"].median()),
                "median_genes": float(frame["QC_ngenes"].median()),
                "median_pct_mitochondrial": float(frame["QC_pct_mitochondrial"].median()),
            }
        )
    sample_manifest = pd.DataFrame(sample_rows).sort_values(
        ["participant_id", "participant_timepoint_id", "sample_id"]
    )
    sample_manifest.to_csv(args.output_dir / "sample_manifest.tsv", sep="\t", index=False)

    participant_rows = []
    for participant_id, frame in obs.groupby("COMBAT_ID", observed=True, sort=True):
        participant_rows.append(
            {
                "participant_id": str(participant_id),
                "cells": int(len(frame)),
                "n_samples": int(frame["scRNASeq_sample_ID"].nunique()),
                "n_participant_timepoints": int(
                    frame["COMBAT_participant_timepoint_ID"].nunique()
                ),
                "sample_ids": collapse(frame["scRNASeq_sample_ID"]),
                "participant_timepoint_ids": collapse(
                    frame["COMBAT_participant_timepoint_ID"]
                ),
                "sources": collapse(frame["Source"]),
                "disease_classifications": collapse(frame["DiseaseClassification"]),
                "institutes": collapse(frame["Institute"]),
                "pool_ids": collapse(frame["Pool_ID"]),
                "n_channels": int(frame["Channel_ID"].nunique()),
            }
        )
    participant_manifest = pd.DataFrame(participant_rows).sort_values("participant_id")
    participant_manifest.to_csv(
        args.output_dir / "participant_manifest.tsv", sep="\t", index=False
    )

    group_summary = (
        sample_manifest.groupby("source", observed=True, sort=True)
        .agg(
            participants=("participant_id", "nunique"),
            samples=("sample_id", "nunique"),
            cells=("cells", "sum"),
            median_cells_per_sample=("cells", "median"),
            min_cells_per_sample=("cells", "min"),
            max_cells_per_sample=("cells", "max"),
        )
        .reset_index()
    )
    group_summary.to_csv(args.output_dir / "source_summary.tsv", sep="\t", index=False)

    feature_manifest = adata.var.copy()
    feature_manifest.insert(0, "feature_name", feature_manifest.index.astype(str))
    feature_manifest.to_csv(args.output_dir / "feature_manifest.tsv", sep="\t", index=False)

    with (args.output_dir / "manifest_summary.txt").open("w") as handle:
        handle.write(f"Cells: {adata.n_obs:,}\n")
        handle.write(f"Participants: {participant_manifest.shape[0]:,}\n")
        handle.write(f"Biological samples: {sample_manifest.shape[0]:,}\n")
        handle.write(
            f"Participant-timepoint IDs: "
            f"{sample_manifest['participant_timepoint_id'].nunique():,}\n"
        )
        handle.write(f"Pools: {obs['Pool_ID'].nunique():,}\n")
        handle.write(f"Channels: {obs['Channel_ID'].nunique():,}\n")
        handle.write(
            f"RNA features: "
            f"{int((feature_manifest['feature_types'] == 'Gene Expression').sum()):,}\n"
        )
        handle.write(
            f"ADT features: "
            f"{int((feature_manifest['feature_types'] == 'Antibody Capture').sum()):,}\n"
        )

    adata.file.close()


if __name__ == "__main__":
    main()
