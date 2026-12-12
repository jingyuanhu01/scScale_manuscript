#!/usr/bin/env python3
"""01: Audit the complete annotated T-cell source used for cell selection."""

from __future__ import annotations

import json

import anndata as ad
import pandas as pd

from pipeline_config import (
    CELL_TYPES,
    CONDITIONS,
    OUTPUTS,
    SOURCE,
    VIEWS,
    condition_lookup,
    strata,
)


OUTPUT = OUTPUTS / "01_source_audit"


def load_cells() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for filename in VIEWS:
        dataset = ad.read_h5ad(SOURCE / filename, backed="r")
        required = {
            "Time_point", "Activation_level", "Cell_type", "Cell_population",
            "Donor", "Sample_id",
        }
        missing = sorted(required.difference(dataset.obs.columns))
        if missing:
            raise ValueError(f"{filename} is missing required columns: {missing}")
        frame = dataset.obs[list(sorted(required))].copy()
        frame.insert(0, "cell_id", dataset.obs_names.astype(str))
        frame["annotation_view"] = filename
        frames.append(frame)
        dataset.file.close()
    cells = pd.concat(frames, ignore_index=True)
    if cells["cell_id"].duplicated().any():
        duplicated = cells.loc[cells["cell_id"].duplicated(), "cell_id"].head().tolist()
        raise ValueError(f"Cells occur in multiple annotated views: {duplicated}")
    return cells


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cells = load_cells()
    lookup = condition_lookup()
    cells["condition"] = [
        lookup.get((str(time_point), str(activation)))
        for time_point, activation in zip(cells["Time_point"], cells["Activation_level"])
    ]
    if cells["condition"].isna().any():
        unknown = (
            cells.loc[cells["condition"].isna(), ["Time_point", "Activation_level"]]
            .drop_duplicates().to_dict("records")
        )
        raise ValueError(f"Unmapped time/activation combinations: {unknown}")
    observed_types = set(cells["Cell_type"].astype(str))
    if observed_types != set(CELL_TYPES):
        raise ValueError(f"Unexpected Cell_type values: {sorted(observed_types)}")

    condition_order = {name: index for index, (name, _, _) in enumerate(CONDITIONS)}
    type_order = {name: index for index, name in enumerate(CELL_TYPES)}
    inventory = (
        cells.assign(
            condition_order=cells["condition"].map(condition_order),
            cell_type_order=cells["Cell_type"].astype(str).map(type_order),
        )
        .groupby(["condition_order", "condition", "cell_type_order", "Cell_type"], observed=True)
        .agg(cells=("cell_id", "size"), donors=("Donor", "nunique"), samples=("Sample_id", "nunique"))
        .reset_index()
        .sort_values(["condition_order", "cell_type_order"])
    )
    observed_strata = set(zip(inventory["condition"], inventory["Cell_type"].astype(str)))
    if observed_strata != set(strata()):
        raise ValueError(f"Expected 12 strata, observed: {sorted(observed_strata)}")
    inventory.to_csv(OUTPUT / "01_condition_celltype_inventory.csv", index=False)

    fine = (
        cells.groupby(
            ["condition", "Cell_type", "Cell_population"], observed=True
        )
        .agg(cells=("cell_id", "size"), donors=("Donor", "nunique"), samples=("Sample_id", "nunique"))
        .reset_index()
    )
    fine["condition_order"] = fine["condition"].map(condition_order)
    fine["cell_type_order"] = fine["Cell_type"].astype(str).map(type_order)
    fine = fine.sort_values(
        ["condition_order", "cell_type_order", "cells"], ascending=[True, True, False]
    )
    fine.to_csv(OUTPUT / "01_fine_population_inventory.csv", index=False)

    manifest = {
        "source_directory": str(SOURCE),
        "annotated_views": list(VIEWS),
        "n_annotated_cells": int(len(cells)),
        "n_unique_cells": int(cells["cell_id"].nunique()),
        "n_donors": int(cells["Donor"].nunique()),
        "n_samples": int(cells["Sample_id"].nunique()),
        "n_conditions": len(CONDITIONS),
        "n_cell_types": len(CELL_TYPES),
        "n_strata": int(len(inventory)),
        "n_fine_populations": int(cells["Cell_population"].nunique()),
        "conditions": [name for name, _, _ in CONDITIONS],
        "cell_types": list(CELL_TYPES),
    }
    (OUTPUT / "01_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
