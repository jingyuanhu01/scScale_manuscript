#!/usr/bin/env python3
"""02: Select and balance three donors using condition coverage only."""

from __future__ import annotations

import json

import anndata as ad
import numpy as np
import pandas as pd

from pipeline_config import (
    CELL_TYPES,
    N_DONORS,
    OUTPUTS,
    RAW_CELLS,
    SELECTION_SEED,
    SOURCE,
    VIEWS,
    condition_lookup,
    strata,
)


OUTPUT = OUTPUTS / "02_three_donor_balanced"


def load_cells() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    required = {
        "Age", "Cell_culture_batch", "Cell_population", "Cell_type", "Donor",
        "Sample_id", "Sex", "Time_point", "Activation_level",
    }
    for filename in VIEWS:
        dataset = ad.read_h5ad(SOURCE / filename, backed="r")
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
        raise ValueError("Annotated cell identifiers are not unique")
    lookup = condition_lookup()
    cells["condition"] = [
        lookup.get((str(time_point), str(activation)))
        for time_point, activation in zip(cells["Time_point"], cells["Activation_level"])
    ]
    if cells["condition"].isna().any():
        raise ValueError("At least one annotated cell has an unmapped condition")
    return cells


def donor_coverage(cells: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    definitions = strata()
    stratum_names = [f"{condition}|{cell_type}" for condition, cell_type in definitions]
    work = cells.copy()
    work["stratum"] = work["condition"] + "|" + work["Cell_type"].astype(str)
    counts = (
        work.groupby(["Donor", "stratum"], observed=True).size()
        .unstack(fill_value=0).reindex(columns=stratum_names, fill_value=0)
    )
    ranking = pd.DataFrame({
        "Donor": counts.index.astype(str),
        "covered_strata": (counts > 0).sum(axis=1).to_numpy(),
        "min_stratum_cells": counts.min(axis=1).to_numpy(),
        "median_stratum_cells": counts.median(axis=1).to_numpy(),
        "total_cells": counts.sum(axis=1).to_numpy(),
        "stratum_cv": (counts.std(axis=1) / counts.mean(axis=1)).to_numpy(),
    })
    ranking = ranking.sort_values(
        ["covered_strata", "min_stratum_cells", "total_cells", "Donor"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    ranking.insert(0, "coverage_rank", np.arange(1, len(ranking) + 1))
    ranking["eligible_all_strata"] = ranking["covered_strata"].eq(len(definitions))
    long_counts = (
        counts.reset_index().melt(id_vars="Donor", var_name="stratum", value_name="available_cells")
    )
    long_counts[["condition", "Cell_type"]] = long_counts["stratum"].str.split(
        "|", n=1, expand=True
    )
    return ranking, long_counts


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cells = load_cells()
    ranking, coverage = donor_coverage(cells)
    eligible = ranking.loc[ranking["eligible_all_strata"]]
    if len(eligible) < N_DONORS:
        raise ValueError(f"Only {len(eligible)} donors cover all 12 strata")
    selected_donors = eligible.head(N_DONORS)["Donor"].tolist()
    selected_coverage = coverage.loc[coverage["Donor"].isin(selected_donors)].copy()
    quota = int(selected_coverage["available_cells"].min())
    if quota <= 0:
        raise ValueError("Selected donors do not cover every stratum")

    selected_frames: list[pd.DataFrame] = []
    allocation_rows: list[dict] = []
    for donor_order, donor in enumerate(selected_donors):
        for stratum_order, (condition, cell_type) in enumerate(strata()):
            pool = cells.loc[
                (cells["Donor"].astype(str) == donor)
                & (cells["condition"] == condition)
                & (cells["Cell_type"].astype(str) == cell_type)
            ].copy()
            seed = SELECTION_SEED + 100_000 * donor_order + 1_000 * stratum_order
            chosen = pool.sample(n=quota, replace=False, random_state=seed).copy()
            chosen["donor_order"] = donor_order
            chosen["stratum_order"] = stratum_order
            chosen["selection_seed"] = seed
            selected_frames.append(chosen)
            allocation_rows.append({
                "donor_order": donor_order,
                "Donor": donor,
                "stratum_order": stratum_order,
                "condition": condition,
                "Cell_type": cell_type,
                "available_cells": int(len(pool)),
                "selected_cells": quota,
            })

    selected = pd.concat(selected_frames, ignore_index=True).sort_values(
        ["donor_order", "stratum_order", "cell_id"]
    ).reset_index(drop=True)
    selected.insert(0, "testing_row", np.arange(len(selected), dtype=np.int64))
    expected_cells = N_DONORS * len(strata()) * quota
    if len(selected) != expected_cells or selected["cell_id"].nunique() != expected_cells:
        raise ValueError("Selection is not the expected number of unique cells")

    raw_cells = pd.read_csv(RAW_CELLS, usecols=["index"], dtype={"index": str})
    if raw_cells["index"].duplicated().any():
        raise ValueError("Canonical raw cell metadata has duplicate identifiers")
    row_lookup = pd.Series(np.arange(len(raw_cells), dtype=np.int64), index=raw_cells["index"])
    selected["source_row"] = selected["cell_id"].map(row_lookup)
    if selected["source_row"].isna().any():
        examples = selected.loc[selected["source_row"].isna(), "cell_id"].head().tolist()
        raise ValueError(f"Selected cells missing from canonical raw matrix: {examples}")
    selected["source_row"] = selected["source_row"].astype(np.int64)

    ranking["selected"] = ranking["Donor"].isin(selected_donors)
    ranking.to_csv(OUTPUT / "02_donor_ranking.csv", index=False)
    selected_coverage.sort_values(["Donor", "condition", "Cell_type"]).to_csv(
        OUTPUT / "02_selected_donor_coverage.csv", index=False
    )
    pd.DataFrame(allocation_rows).to_csv(OUTPUT / "02_allocation.csv", index=False)
    selected.to_csv(OUTPUT / "02_selected_cells.csv.gz", index=False)
    (
        selected.groupby(["Donor", "condition", "Cell_type", "Cell_population"], observed=True)
        .size().rename("selected_cells").reset_index()
        .sort_values(["Donor", "condition", "Cell_type", "selected_cells"],
                     ascending=[True, True, True, False])
        .to_csv(OUTPUT / "02_fine_population_audit.csv", index=False)
    )
    donor_metadata = (
        selected.groupby("Donor", observed=True)
        .agg(
            selected_cells=("cell_id", "size"),
            samples=("Sample_id", "nunique"),
            age=("Age", "first"),
            sex=("Sex", "first"),
            culture_batch=("Cell_culture_batch", "first"),
        ).reset_index()
    )
    donor_metadata.to_csv(OUTPUT / "02_selected_donor_metadata.csv", index=False)

    manifest = {
        "selection_seed": SELECTION_SEED,
        "donor_selection_rule": (
            "rank donors by covered_strata descending, minimum stratum cells descending, "
            "total cells descending, then donor ID ascending"
        ),
        "selected_donors": selected_donors,
        "n_donors": N_DONORS,
        "n_strata_per_donor": len(strata()),
        "cells_per_donor_stratum": quota,
        "selected_cells": int(len(selected)),
        "sampling_variables": ["Donor", "condition", "Cell_type"],
        "variables_not_used_for_selection": [
            "Cell_population", "Activation_pseudotime", "n_counts", "n_genes",
            "percent_mito", "Phase", "expression", "MI", "downstream task metrics",
        ],
        "selected_donor_metadata": donor_metadata.to_dict("records"),
    }
    (OUTPUT / "02_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
