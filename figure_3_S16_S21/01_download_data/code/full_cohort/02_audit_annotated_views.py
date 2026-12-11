#!/usr/bin/env python3
"""02: Audit study-provided annotated T-cell H5AD views before cohort selection."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path("/n/holylabs/rongma_lab/Lab/scaling_law")
WORK = ROOT / "jingyuan/tcell_information_scaling"
INPUT = WORK / "input/raw"
OUTPUT = WORK / "outputs/02_source_audit"

FILES = (
    "restingCells_CD4only_HVGs_processed.h5ad",
    "stimulatedCells_highlyActiveCD4_16h_HVGs_processed.h5ad",
    "stimulatedCells_highlyActiveCD4_40h_HVGs_processed.h5ad",
    "stimulatedCells_highlyActiveCD4_5d_HVGs_processed.h5ad",
    "stimulatedCells_lowlyActiveCD4_HVGs_processed.h5ad",
)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, object]] = []
    category_rows: list[dict[str, object]] = []
    for filename in FILES:
        path = INPUT / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
        dataset = ad.read_h5ad(path, backed="r")
        sample = dataset.X[: min(1_000, dataset.n_obs)]
        sample_values = sample.data if sparse.issparse(sample) else np.asarray(sample).ravel()
        row_totals = np.asarray(sample.sum(axis=1)).ravel()
        reported_totals = pd.to_numeric(
            dataset.obs.iloc[: len(row_totals)]["n_counts"], errors="coerce"
        ).to_numpy()
        summary = {
            "file": filename,
            "n_cells": int(dataset.n_obs),
            "n_genes": int(dataset.n_vars),
            "obs_columns": list(dataset.obs.columns.astype(str)),
            "var_columns": list(dataset.var.columns.astype(str)),
            "layers": list(dataset.layers.keys()),
            "has_raw": dataset.raw is not None,
            "x_dtype": str(dataset.X.dtype),
            "sample_nonzero_values": int(len(sample_values)),
            "sample_fraction_integer_valued": float(
                np.mean(np.isclose(sample_values, np.round(sample_values)))
            ),
            "sample_median_x_row_sum": float(np.median(row_totals)),
            "sample_median_reported_n_counts": float(np.nanmedian(reported_totals)),
            "sample_row_sum_reported_correlation": float(
                np.corrcoef(row_totals, reported_totals)[0, 1]
            ),
        }
        summaries.append(summary)
        for column in dataset.obs.columns:
            counts = dataset.obs[column].astype(str).value_counts(dropna=False)
            if len(counts) <= 50:
                for value, count in counts.items():
                    category_rows.append({
                        "file": filename,
                        "column": str(column),
                        "value": str(value),
                        "n_cells": int(count),
                    })
        dataset.file.close()

    (OUTPUT / "02_annotated_view_manifest.json").write_text(
        json.dumps(summaries, indent=2) + "\n"
    )
    pd.DataFrame(category_rows).to_csv(
        OUTPUT / "02_annotated_view_categories.csv", index=False
    )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
