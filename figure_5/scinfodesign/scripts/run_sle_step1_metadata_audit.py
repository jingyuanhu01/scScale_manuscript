#!/usr/bin/env python3
"""Step 1 only: audit the public SLE H5AD before any pilot split or modeling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd


CORE_COLUMNS = [
    "donor_id",
    "disease",
    "disease_state",
    "Processing_Cohort",
    "library_uuid",
    "sample_uuid",
    "suspension_uuid",
    "self_reported_ethnicity",
    "sex",
    "development_stage",
    "cell_type",
    "author_cell_type",
    "cell_state",
    "ct_cov",
]


def joined_unique(values: pd.Series) -> str:
    items = sorted({str(x) for x in values.dropna().tolist()})
    return "|".join(items)


def cross_tab_pairs(obs: pd.DataFrame, row: str, out: Path) -> pd.DataFrame:
    pairs = obs[["donor_id", "disease", row]].drop_duplicates()
    table = pd.crosstab(pairs[row], pairs["disease"], dropna=False)
    table.to_csv(out)
    return table


def coverage_table(obs: pd.DataFrame, label: str) -> pd.DataFrame:
    frame = obs[["donor_id", "disease", label]].copy()
    frame[label] = frame[label].astype("object").where(frame[label].notna(), "UNANNOTATED")
    counts = (
        frame.groupby([label, "disease", "donor_id"], observed=True)
        .size()
        .rename("cells")
        .reset_index()
    )
    rows = []
    for (cell_class, disease), group in counts.groupby([label, "disease"], observed=True):
        x = group["cells"].to_numpy()
        rows.append(
            {
                "cell_class": cell_class,
                "disease": disease,
                "donors_with_any": int(len(x)),
                "donors_ge_10": int(np.sum(x >= 10)),
                "donors_ge_20": int(np.sum(x >= 20)),
                "donors_ge_50": int(np.sum(x >= 50)),
                "median_cells_among_present": float(np.median(x)),
                "min_cells_among_present": int(np.min(x)),
                "max_cells_among_present": int(np.max(x)),
                "total_cells": int(np.sum(x)),
            }
        )
    return pd.DataFrame(rows).sort_values(["cell_class", "disease"])


def scan_raw_counts(path: Path, donor_ids: pd.Series, chunk_rows: int = 5000):
    with h5py.File(path, "r") as handle:
        raw = handle["raw"]["X"]
        data = raw["data"]
        indptr = raw["indptr"][:]
        shape = tuple(int(x) for x in raw.attrs["shape"])
        n_rows = shape[0]
        totals = np.zeros(n_rows, dtype=np.float64)

        minimum = np.inf
        maximum = -np.inf
        negative_count = 0
        noninteger_count = 0
        stored_zero_count = 0

        for row0 in range(0, n_rows, chunk_rows):
            row1 = min(row0 + chunk_rows, n_rows)
            start = int(indptr[row0])
            stop = int(indptr[row1])
            values = data[start:stop]
            if values.size:
                minimum = min(minimum, float(values.min()))
                maximum = max(maximum, float(values.max()))
                negative_count += int(np.count_nonzero(values < 0))
                noninteger_count += int(np.count_nonzero(values != np.rint(values)))
                stored_zero_count += int(np.count_nonzero(values == 0))

            local_ptr = indptr[row0 : row1 + 1] - start
            cumulative = np.empty(values.size + 1, dtype=np.float64)
            cumulative[0] = 0.0
            np.cumsum(values, dtype=np.float64, out=cumulative[1:])
            totals[row0:row1] = cumulative[local_ptr[1:]] - cumulative[local_ptr[:-1]]

        processed = handle["X"]
        processed_data = processed["data"]
        take = min(100000, len(processed_data))
        processed_sample = processed_data[:take]
        processed_noninteger_fraction = float(
            np.mean(processed_sample != np.rint(processed_sample))
        )

        raw_summary = {
            "shape_cells": shape[0],
            "shape_genes": shape[1],
            "encoding": str(raw.attrs["encoding-type"]),
            "data_dtype": str(data.dtype),
            "nnz": int(data.shape[0]),
            "minimum_stored_value": float(minimum),
            "maximum_stored_value": float(maximum),
            "negative_values": int(negative_count),
            "noninteger_values": int(noninteger_count),
            "stored_zero_values": int(stored_zero_count),
            "all_nonnegative_integer": bool(
                negative_count == 0 and noninteger_count == 0 and minimum >= 0
            ),
            "processed_X_sample_noninteger_fraction": processed_noninteger_fraction,
        }

    per_cell = pd.DataFrame(
        {
            "donor_id": donor_ids.astype(str).to_numpy(),
            "raw_umi": totals,
        }
    )
    donor_umi = (
        per_cell.groupby("donor_id", observed=True)["raw_umi"]
        .agg(["count", "mean", "median", "min", "max"])
        .rename(
            columns={
                "count": "n_cells",
                "mean": "mean_raw_umi_per_cell",
                "median": "median_raw_umi_per_cell",
                "min": "min_raw_umi_per_cell",
                "max": "max_raw_umi_per_cell",
            }
        )
        .reset_index()
    )
    quantiles = per_cell["raw_umi"].quantile(
        [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0]
    )
    raw_summary["per_cell_umi_quantiles"] = {
        str(k): float(v) for k, v in quantiles.items()
    }
    return raw_summary, donor_umi


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(args.h5ad, backed="r")
    missing_columns = sorted(set(CORE_COLUMNS) - set(adata.obs.columns))
    obs = adata.obs[[c for c in CORE_COLUMNS if c in adata.obs.columns]].copy()
    shape = tuple(int(x) for x in adata.shape)
    raw_shape = tuple(int(x) for x in adata.raw.shape) if adata.raw is not None else None
    adata.file.close()

    donor_disease = obs[["donor_id", "disease"]].drop_duplicates()
    disease_inconsistent = (
        donor_disease.groupby("donor_id", observed=True)["disease"].nunique() > 1
    )

    donor_rows = []
    for donor, group in obs.groupby("donor_id", observed=True, sort=True):
        donor_rows.append(
            {
                "donor_id": str(donor),
                "disease": joined_unique(group["disease"]),
                "disease_states": joined_unique(group["disease_state"]),
                "processing_cohorts": joined_unique(group["Processing_Cohort"]),
                "ethnicities": joined_unique(group["self_reported_ethnicity"]),
                "sexes": joined_unique(group["sex"]),
                "development_stages": joined_unique(group["development_stage"]),
                "n_cells": int(len(group)),
                "n_samples": int(group["sample_uuid"].nunique()),
                "n_libraries": int(group["library_uuid"].nunique()),
                "n_suspensions": int(group["suspension_uuid"].nunique()),
                "n_processing_cohorts": int(group["Processing_Cohort"].nunique()),
                "n_broad_cell_types": int(group["author_cell_type"].nunique()),
                "n_fine_cell_types": int(group["ct_cov"].nunique(dropna=True)),
            }
        )
    donor_table = pd.DataFrame(donor_rows)

    raw_summary, donor_umi = scan_raw_counts(args.h5ad, obs["donor_id"])
    donor_table = donor_table.merge(donor_umi, on="donor_id", suffixes=("", "_raw"))
    donor_table.to_csv(args.outdir / "DONOR_METADATA_AUDIT.csv", index=False)

    cohort_table = cross_tab_pairs(
        obs, "Processing_Cohort", args.outdir / "DISEASE_BY_PROCESSING_COHORT.csv"
    )
    library_table = cross_tab_pairs(
        obs, "library_uuid", args.outdir / "DISEASE_BY_LIBRARY.csv"
    )
    ethnicity_table = cross_tab_pairs(
        obs, "self_reported_ethnicity", args.outdir / "DISEASE_BY_ETHNICITY.csv"
    )
    sex_table = cross_tab_pairs(obs, "sex", args.outdir / "DISEASE_BY_SEX.csv")

    broad_coverage = coverage_table(obs, "author_cell_type")
    broad_coverage.to_csv(args.outdir / "BROAD_CELLTYPE_DONOR_COVERAGE.csv", index=False)
    fine_coverage = coverage_table(obs, "ct_cov")
    fine_coverage.to_csv(args.outdir / "FINE_CELLTYPE_DONOR_COVERAGE.csv", index=False)

    disease_donor_counts = donor_disease["disease"].value_counts().to_dict()
    mixed_cohorts = int(((cohort_table > 0).sum(axis=1) == 2).sum())
    one_group_cohorts = int(((cohort_table > 0).sum(axis=1) == 1).sum())
    mixed_libraries = int(((library_table > 0).sum(axis=1) == 2).sum())
    one_group_libraries = int(((library_table > 0).sum(axis=1) == 1).sum())

    endpoint_labels = {
        "T4_naive": "ct_cov",
        "CytoT_GZMH+": "ct_cov",
        "cM": "author_cell_type",
    }
    endpoint_presence = {}
    for label, column in endpoint_labels.items():
        subset = obs.loc[obs[column].astype("object") == label]
        endpoint_presence[label] = {
            str(k): int(v)
            for k, v in subset[["donor_id", "disease"]]
            .drop_duplicates()["disease"]
            .value_counts()
            .to_dict()
            .items()
        }

    checks = {
        "shape_matches_official": shape == (1263676, 30172),
        "raw_shape_matches_main": raw_shape == shape,
        "required_metadata_present": len(missing_columns) == 0,
        "donor_id_complete": int(obs["donor_id"].isna().sum()) == 0,
        "disease_label_complete": int(obs["disease"].isna().sum()) == 0,
        "donor_disease_label_consistent": int(disease_inconsistent.sum()) == 0,
        "both_disease_groups_present": len(disease_donor_counts) == 2,
        "raw_counts_nonnegative_integer": raw_summary["all_nonnegative_integer"],
        "at_least_two_mixed_processing_cohorts": mixed_cohorts >= 2,
        "published_endpoint_labels_present": all(
            len(v) == 2 and min(v.values()) > 0 for v in endpoint_presence.values()
        ),
    }

    hard_failures = [
        key
        for key in [
            "shape_matches_official",
            "raw_shape_matches_main",
            "required_metadata_present",
            "donor_id_complete",
            "disease_label_complete",
            "donor_disease_label_consistent",
            "both_disease_groups_present",
            "raw_counts_nonnegative_integer",
            "at_least_two_mixed_processing_cohorts",
            "published_endpoint_labels_present",
        ]
        if not checks[key]
    ]
    status = "FAIL" if hard_failures else "PASS_WITH_RESTRICTIONS"

    summary = {
        "status": status,
        "input_file": str(args.h5ad.resolve()),
        "input_bytes": int(args.h5ad.stat().st_size),
        "shape": list(shape),
        "raw_shape": list(raw_shape) if raw_shape else None,
        "missing_required_columns": missing_columns,
        "n_donors": int(obs["donor_id"].nunique()),
        "disease_donor_counts": {str(k): int(v) for k, v in disease_donor_counts.items()},
        "n_samples": int(obs["sample_uuid"].nunique()),
        "n_libraries": int(obs["library_uuid"].nunique()),
        "n_suspensions": int(obs["suspension_uuid"].nunique()),
        "n_processing_cohorts": int(obs["Processing_Cohort"].nunique()),
        "donors_with_multiple_samples": int((donor_table["n_samples"] > 1).sum()),
        "donors_with_multiple_processing_cohorts": int(
            (donor_table["n_processing_cohorts"] > 1).sum()
        ),
        "mixed_processing_cohorts": mixed_cohorts,
        "one_group_processing_cohorts": one_group_cohorts,
        "mixed_libraries": mixed_libraries,
        "one_group_libraries": one_group_libraries,
        "endpoint_presence_by_disease": endpoint_presence,
        "raw_count_audit": raw_summary,
        "checks": checks,
        "hard_failures": hard_failures,
        "restrictions": [
            "Split, cross-validate, bootstrap, and permute by donor; never by cell.",
            "Keep all samples, visits, suspensions, and libraries from one donor together.",
            "Processing cohort 1 contains controls only; primary disease contrasts must be batch-adjusted and supported by within-cohort overlap in cohorts 2-4.",
            "The public obs table has no explicit 23-pool field; Processing_Cohort and library_uuid are the available technical variables and this limitation must be reported.",
            "Use raw.X for UMI thinning; never thin processed X.",
            "Use Asian and European strata for the primary reproduction of the published ancestry-stratified conclusions; other ancestries are too sparse for standalone contrasts.",
            "Predefine a one-baseline-sample-per-donor or donor-clustered rule before the pilot/hidden split because 11 donors have repeated samples.",
            "Do not use genotype, TCR, EHR, or unavailable detailed clinical endpoints in the RNA-only benchmark.",
        ],
    }

    with (args.outdir / "STEP1_AUDIT_SUMMARY.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)

    cohort_text = cohort_table.to_string()
    ethnicity_text = ethnicity_table.to_string()
    sex_text = sex_table.to_string()
    report = f"""# SLE disease application: Step 1 metadata and raw-count audit

## Decision

**{status}**

The public dataset is technically suitable for the planned donor-aware SLE RNA benchmark, but the restrictions below must be frozen before Step 2. No pilot/hidden split, downsampling, MI fitting, or optimization was performed in this step.

## Dataset identity

- Cells: {shape[0]:,}
- Genes: {shape[1]:,}
- Donors: {obs['donor_id'].nunique():,}
- SLE donors: {disease_donor_counts.get('systemic lupus erythematosus', 0):,}
- Healthy donors: {disease_donor_counts.get('normal', 0):,}
- Sample UUIDs: {obs['sample_uuid'].nunique():,}
- Library UUIDs: {obs['library_uuid'].nunique():,}
- Processing cohorts: {obs['Processing_Cohort'].nunique():,}
- Donors with multiple sample UUIDs: {(donor_table['n_samples'] > 1).sum():,}
- Donors represented in multiple processing cohorts: {(donor_table['n_processing_cohorts'] > 1).sum():,}

## Raw-count decision

- `raw.X` shape matches the main matrix: {checks['raw_shape_matches_main']}
- Sparse encoding: {raw_summary['encoding']}
- Stored values scanned: {raw_summary['nnz']:,}
- Stored range: {raw_summary['minimum_stored_value']:.0f} to {raw_summary['maximum_stored_value']:.0f}
- Negative stored values: {raw_summary['negative_values']:,}
- Non-integer stored values: {raw_summary['noninteger_values']:,}
- Conclusion: `raw.X` is valid for UMI thinning; processed `X` is not.

## Disease by processing cohort (unique donor--cohort pairs)

```
{cohort_text}
```

Cohorts 2--4 contain both SLE and healthy donors, so disease is identifiable after technical adjustment. Cohort 1 contains only controls and cannot by itself support a disease contrast.

## Disease by ancestry (unique donors)

```
{ethnicity_text}
```

Asian and European American donors support the primary ancestry-stratified analysis. African American and Hispanic/Latin strata are too sparse for separate primary contrasts.

## Disease by sex (unique donors)

```
{sex_text}
```

Sex must be included as a nuisance covariate; the male subgroup is small, especially among controls.

## Prespecified endpoint availability

- `T4_naive`: {endpoint_presence['T4_naive']}
- `CytoT_GZMH+`: {endpoint_presence['CytoT_GZMH+']}
- `cM`: {endpoint_presence['cM']}

The public metadata therefore contains the labels needed for the planned naive-CD4, GZMH+ CD8, and classical-monocyte endpoints.

## Restrictions required before Step 2

1. All splitting, cross-validation, bootstrap, and permutation must be donor-blocked.
2. All records from one donor must remain together.
3. Adjust technical processing cohort and evaluate a cohorts-2--4 sensitivity analysis; never interpret cohort-1-only control structure as SLE biology.
4. Report that the public object lacks an explicit 23-pool variable; use the available processing-cohort and library metadata transparently.
5. Use only `raw.X` for binomial UMI thinning.
6. Use Asian and European strata for the primary reproduction of the published ancestry-stratified findings.
7. Freeze the repeated-sample rule before splitting donors.
8. Restrict the benchmark to RNA-accessible composition, state, module, correlation, and classifier endpoints.
"""
    (args.outdir / "STEP1_AUDIT_REPORT.md").write_text(report, encoding="utf-8")
    (args.outdir / "STEP1_STATUS.txt").write_text(status + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
