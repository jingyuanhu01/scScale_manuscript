#!/usr/bin/env python3
"""Freeze the donor-level pilot/validation split for the SLE application.

This step deliberately does not inspect gene-specific expression, disease-effect
sizes, mutual information, classifier performance, or downstream endpoints.
The pilot is enriched for technical information within prespecified
disease--ancestry strata and contains a smaller maximin robustness component.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd


SLE = "systemic lupus erythematosus"
CONTROL = "normal"
PRIMARY_ANCESTRIES = ("Asian", "European American")
PILOT_PER_GROUP = 39
REFERENCE_FRACTION = 0.75
PRIMARY_STATES = {CONTROL: "na"}


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def parse_age(value: object) -> float:
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(value))
    return float(match.group(1)) if match else float("nan")


def donor_primary_state(group: pd.DataFrame) -> str:
    disease = str(group["disease"].iloc[0])
    states = set(group["disease_state"].astype(str))
    if disease == CONTROL:
        return "na"
    if "flare" in states:
        return "flare"
    if "managed" in states:
        return "managed"
    raise ValueError(f"No eligible pretreatment SLE state for donor {group.name}: {states}")


def scan_raw_cell_totals(path: Path, chunk_rows: int = 5000) -> np.ndarray:
    """Return total raw UMI for every cell without materializing raw.X."""
    with h5py.File(path, "r") as handle:
        raw = handle["raw"]["X"]
        values = raw["data"]
        indptr = raw["indptr"][:]
        n_rows = int(raw.attrs["shape"][0])
        totals = np.zeros(n_rows, dtype=np.float64)
        for row0 in range(0, n_rows, chunk_rows):
            row1 = min(row0 + chunk_rows, n_rows)
            start = int(indptr[row0])
            stop = int(indptr[row1])
            block = values[start:stop]
            local_ptr = indptr[row0 : row1 + 1] - start
            cumulative = np.empty(block.size + 1, dtype=np.float64)
            cumulative[0] = 0.0
            np.cumsum(block, dtype=np.float64, out=cumulative[1:])
            totals[row0:row1] = cumulative[local_ptr[1:]] - cumulative[local_ptr[:-1]]
    return totals


def largest_remainder_quotas(counts: pd.Series, total: int) -> dict[str, int]:
    raw = total * counts / counts.sum()
    quotas = np.floor(raw).astype(int)
    remaining = int(total - quotas.sum())
    order = sorted(counts.index, key=lambda x: (-(raw[x] - quotas[x]), str(x)))
    for key in order[:remaining]:
        quotas[key] += 1
    return {str(k): int(v) for k, v in quotas.items()}


def zscore(values: pd.Series) -> np.ndarray:
    x = values.to_numpy(dtype=float)
    finite = np.isfinite(x)
    if not finite.all():
        fill = float(np.nanmedian(x))
        x[~finite] = fill
    scale = float(np.std(x, ddof=0))
    if scale <= 1e-12:
        return np.zeros_like(x)
    return (x - float(np.mean(x))) / scale


def maximin_robustness(
    stratum: pd.DataFrame, selected_ids: list[str], number: int
) -> list[str]:
    """Choose metadata-diverse donors, seeded by the high-information set."""
    if number <= 0:
        return []
    work = stratum.sort_values("donor_id").reset_index(drop=True).copy()
    features = pd.DataFrame(index=work.index)
    features["age"] = zscore(work["age"])
    features["log_cells"] = zscore(np.log1p(work["n_primary_cells"]))
    features["log_depth"] = zscore(np.log1p(work["mean_raw_umi_per_cell"]))
    features["male"] = zscore((work["sex"] == "male").astype(float))
    for cohort in (1, 2, 3, 4):
        features[f"cohort_{cohort}"] = zscore(work[f"cohort_fraction_{cohort}"])
    matrix = features.to_numpy(dtype=float)
    id_to_index = {x: i for i, x in enumerate(work["donor_id"])}
    chosen = [id_to_index[x] for x in selected_ids]
    available = [i for i in range(len(work)) if i not in chosen]
    added: list[str] = []
    for _ in range(number):
        best = None
        best_key = None
        for i in available:
            distance = min(float(np.linalg.norm(matrix[i] - matrix[j])) for j in chosen)
            key = (distance, float(work.loc[i, "technical_information_score"]), str(work.loc[i, "donor_id"]))
            if best_key is None or key[:2] > best_key[:2] or (
                key[:2] == best_key[:2] and key[2] < best_key[2]
            ):
                best = i
                best_key = key
        assert best is not None
        donor = str(work.loc[best, "donor_id"])
        added.append(donor)
        chosen.append(best)
        available.remove(best)
    return added


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    columns = [
        "donor_id",
        "disease",
        "disease_state",
        "self_reported_ethnicity",
        "sex",
        "development_stage",
        "Processing_Cohort",
        "sample_uuid",
        "library_uuid",
        "author_cell_type",
        "ct_cov",
    ]
    adata = ad.read_h5ad(args.h5ad, backed="r")
    obs = adata.obs[columns].copy()
    adata.file.close()
    obs["_raw_row"] = np.arange(len(obs), dtype=np.int64)
    obs["donor_id"] = obs["donor_id"].astype(str)

    primary_state = (
        obs.groupby("donor_id", observed=True, sort=True)
        .apply(donor_primary_state, include_groups=False)
        .rename("primary_state")
    )
    obs = obs.join(primary_state, on="donor_id")
    primary = obs.loc[obs["disease_state"].astype(str) == obs["primary_state"]].copy()

    raw_umi = scan_raw_cell_totals(args.h5ad)
    primary["raw_umi"] = raw_umi[primary["_raw_row"].to_numpy(dtype=np.int64)]

    donor_rows = []
    for donor, group in primary.groupby("donor_id", observed=True, sort=True):
        cohorts = group["Processing_Cohort"].astype(float).astype(int)
        cohort_fraction = cohorts.value_counts(normalize=True).to_dict()
        donor_rows.append(
            {
                "donor_id": str(donor),
                "disease": str(group["disease"].iloc[0]),
                "ancestry": str(group["self_reported_ethnicity"].iloc[0]),
                "sex": str(group["sex"].iloc[0]),
                "age": parse_age(group["development_stage"].iloc[0]),
                "primary_state": str(group["primary_state"].iloc[0]),
                "n_primary_cells": int(len(group)),
                "mean_raw_umi_per_cell": float(group["raw_umi"].mean()),
                "median_raw_umi_per_cell": float(group["raw_umi"].median()),
                "n_primary_samples": int(group["sample_uuid"].nunique()),
                "n_primary_libraries": int(group["library_uuid"].nunique()),
                "dominant_processing_cohort": int(cohorts.value_counts().index[0]),
                **{
                    f"cohort_fraction_{c}": float(cohort_fraction.get(c, 0.0))
                    for c in (1, 2, 3, 4)
                },
            }
        )
    donors = pd.DataFrame(donor_rows)
    donors["eligible_primary"] = donors["disease"].isin([SLE, CONTROL]) & donors[
        "ancestry"
    ].isin(PRIMARY_ANCESTRIES)
    eligible = donors.loc[donors["eligible_primary"]].copy()

    # Information score uses only technical yield, and only within the fixed
    # disease--ancestry stratum. It never uses a gene, cell-type proportion,
    # MI, differential expression statistic, or classifier output.
    eligible["cell_yield_percentile"] = eligible.groupby(
        ["disease", "ancestry"], observed=True
    )["n_primary_cells"].rank(pct=True, method="average")
    eligible["depth_percentile"] = eligible.groupby(
        ["disease", "ancestry"], observed=True
    )["mean_raw_umi_per_cell"].rank(pct=True, method="average")
    eligible["technical_information_score"] = 0.5 * (
        eligible["cell_yield_percentile"] + eligible["depth_percentile"]
    )

    ancestry_quotas: dict[str, dict[str, int]] = {}
    selections: list[dict[str, object]] = []
    for disease in (SLE, CONTROL):
        disease_frame = eligible.loc[eligible["disease"] == disease]
        quotas = largest_remainder_quotas(
            disease_frame["ancestry"].value_counts(), PILOT_PER_GROUP
        )
        ancestry_quotas[disease] = quotas
        for ancestry in PRIMARY_ANCESTRIES:
            quota = quotas[ancestry]
            stratum = disease_frame.loc[disease_frame["ancestry"] == ancestry].copy()
            n_reference = int(round(REFERENCE_FRACTION * quota))
            reference = (
                stratum.sort_values(
                    ["technical_information_score", "donor_id"],
                    ascending=[False, True],
                )
                .head(n_reference)["donor_id"]
                .astype(str)
                .tolist()
            )
            robustness = maximin_robustness(stratum, reference, quota - n_reference)
            for order, donor in enumerate(reference, start=1):
                selections.append(
                    {
                        "donor_id": donor,
                        "pilot_tier": "information_reference",
                        "tier_order_within_stratum": order,
                    }
                )
            for order, donor in enumerate(robustness, start=1):
                selections.append(
                    {
                        "donor_id": donor,
                        "pilot_tier": "robustness_maximin",
                        "tier_order_within_stratum": order,
                    }
                )

    selected = pd.DataFrame(selections)
    if selected["donor_id"].duplicated().any():
        raise RuntimeError("A donor was selected more than once")

    manifest = donors.merge(
        eligible[
            [
                "donor_id",
                "cell_yield_percentile",
                "depth_percentile",
                "technical_information_score",
            ]
        ],
        on="donor_id",
        how="left",
    ).merge(selected, on="donor_id", how="left")
    manifest["role"] = np.where(
        ~manifest["eligible_primary"],
        "excluded_nonprimary_ancestry",
        np.where(manifest["pilot_tier"].notna(), "pilot", "sealed_validation"),
    )
    manifest["selection_rule_version"] = "SLE_STEP2_INFO_RICH_V1"
    manifest = manifest.sort_values(["role", "disease", "ancestry", "donor_id"])
    manifest.to_csv(args.outdir / "FROZEN_DONOR_ROLE_MANIFEST.csv", index=False)

    state_table = manifest[
        ["donor_id", "disease", "primary_state", "n_primary_samples", "role"]
    ].copy()
    state_table.to_csv(args.outdir / "FROZEN_PRIMARY_SAMPLE_RULE.csv", index=False)

    eligible_manifest = manifest.loc[manifest["eligible_primary"]].copy()
    balance = (
        eligible_manifest.groupby(["role", "disease", "ancestry"], observed=True)
        .size()
        .rename("donors")
        .reset_index()
    )
    balance.to_csv(args.outdir / "ROLE_BY_DISEASE_ANCESTRY.csv", index=False)

    cohort_rows = []
    for role in ("pilot", "sealed_validation"):
        frame = eligible_manifest.loc[eligible_manifest["role"] == role]
        for disease in (SLE, CONTROL):
            group = frame.loc[frame["disease"] == disease]
            for cohort in (1, 2, 3, 4):
                cohort_rows.append(
                    {
                        "role": role,
                        "disease": disease,
                        "processing_cohort": cohort,
                        "donors_with_any_cells": int(
                            (group[f"cohort_fraction_{cohort}"] > 0).sum()
                        ),
                        "dominant_cohort_donors": int(
                            (group["dominant_processing_cohort"] == cohort).sum()
                        ),
                    }
                )
    cohort_balance = pd.DataFrame(cohort_rows)
    cohort_balance.to_csv(args.outdir / "ROLE_BY_PROCESSING_COHORT.csv", index=False)

    quality = (
        eligible_manifest.groupby(["role", "disease"], observed=True)
        .agg(
            donors=("donor_id", "size"),
            median_cells=("n_primary_cells", "median"),
            q10_cells=("n_primary_cells", lambda x: x.quantile(0.10)),
            median_umi_per_cell=("mean_raw_umi_per_cell", "median"),
            q10_umi_per_cell=("mean_raw_umi_per_cell", lambda x: x.quantile(0.10)),
            median_information_score=("technical_information_score", "median"),
        )
        .reset_index()
    )
    quality.to_csv(args.outdir / "ROLE_TECHNICAL_SUMMARY.csv", index=False)

    # Endpoint labels are inspected only after role assignment has been frozen.
    donor_roles = manifest.set_index("donor_id")["role"]
    primary["role"] = primary["donor_id"].map(donor_roles)
    endpoint_rows = []
    for label, column in (
        ("T4_naive", "ct_cov"),
        ("CytoT_GZMH+", "ct_cov"),
        ("cM", "author_cell_type"),
    ):
        present = primary.loc[primary[column].astype(str) == label, ["donor_id", "disease", "role"]].drop_duplicates()
        for (role, disease), group in present.groupby(["role", "disease"], observed=True):
            endpoint_rows.append(
                {
                    "endpoint": label,
                    "role": role,
                    "disease": disease,
                    "donors_with_any_cells": int(group["donor_id"].nunique()),
                }
            )
    endpoint_coverage = pd.DataFrame(endpoint_rows)
    endpoint_coverage.to_csv(args.outdir / "POSTLOCK_ENDPOINT_COVERAGE.csv", index=False)

    pilot = eligible_manifest.loc[eligible_manifest["role"] == "pilot"]
    hidden = eligible_manifest.loc[eligible_manifest["role"] == "sealed_validation"]
    cohort_overlap_ok = True
    for cohort in (2, 3, 4):
        for disease in (SLE, CONTROL):
            count = int(
                (
                    (pilot["disease"] == disease)
                    & (pilot[f"cohort_fraction_{cohort}"] > 0)
                ).sum()
            )
            cohort_overlap_ok &= count >= 2

    checks = {
        "eligible_primary_donors": int(len(eligible)) == 256,
        "pilot_total": int(len(pilot)) == 78,
        "pilot_balanced_disease": pilot["disease"].value_counts().to_dict()
        == {SLE: 39, CONTROL: 39},
        "validation_total": int(len(hidden)) == 178,
        "donor_roles_unique": not manifest["donor_id"].duplicated().any(),
        "pilot_has_two_or_more_per_disease_in_cohorts_2_to_4": bool(cohort_overlap_ok),
        "no_treated_cells_in_primary_state": not bool(
            (primary["disease_state"].astype(str) == "treated").any()
        ),
    }
    status = "PASS" if all(checks.values()) else "FAIL"

    manifest_path = args.outdir / "FROZEN_DONOR_ROLE_MANIFEST.csv"
    summary = {
        "status": status,
        "selection_rule_version": "SLE_STEP2_INFO_RICH_V1",
        "input_h5ad": str(args.h5ad.resolve()),
        "input_sha256": sha256_file(args.h5ad),
        "eligible_population": {
            "ancestries": list(PRIMARY_ANCESTRIES),
            "donors": int(len(eligible)),
        },
        "primary_sample_rule": {
            "healthy": "state=na",
            "SLE": "pre-treatment flare if present; otherwise managed",
            "treated": "excluded from primary; retained only for later supplementary work",
            "same_state_technical_replicates": "combined; all records remain donor-blocked",
        },
        "pilot": {
            "donors": int(len(pilot)),
            "fraction_of_eligible": float(len(pilot) / len(eligible)),
            "disease_counts": {
                str(k): int(v) for k, v in pilot["disease"].value_counts().items()
            },
            "ancestry_quotas_within_disease": ancestry_quotas,
            "reference_fraction_target": REFERENCE_FRACTION,
            "reference_donors": int((pilot["pilot_tier"] == "information_reference").sum()),
            "robustness_donors": int((pilot["pilot_tier"] == "robustness_maximin").sum()),
        },
        "sealed_validation": {
            "donors": int(len(hidden)),
            "disease_counts": {
                str(k): int(v) for k, v in hidden["disease"].value_counts().items()
            },
        },
        "selection_inputs": [
            "disease label (quota only)",
            "ancestry (quota only)",
            "sex and age (robustness coverage only)",
            "processing-cohort fractions (robustness coverage only)",
            "primary-state cell yield and raw UMI/cell (technical information score)",
        ],
        "forbidden_selection_inputs": [
            "gene-specific expression",
            "cell-type abundance",
            "differential-expression effects or p-values",
            "mutual information or q(U)",
            "classifier/AUC results",
            "hidden-validation performance",
        ],
        "checks": checks,
        "manifest_sha256": sha256_file(manifest_path),
    }
    with (args.outdir / "STEP2_SPLIT_SUMMARY.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)

    report = f"""# SLE disease application: Step 2 frozen pilot/validation split

## Decision

**{status}**

The donor roles are now frozen under `SLE_STEP2_INFO_RICH_V1`. No gene-specific
expression, disease effect, MI, q(U), optimization result, or classifier output
was used to select a donor.

## Primary cohort and repeated-sample rule

- Primary ancestries: Asian and European American.
- Eligible donors: {len(eligible)}.
- Healthy donors use `disease_state=na`.
- SLE donors use a pre-treatment flare sample when present; otherwise managed.
- Treated samples are excluded from the primary analysis.
- Same-state technical records are combined, but every record from a donor stays
  in that donor's role.

## Frozen roles

- Pilot: {len(pilot)} donors ({len(pilot)/len(eligible):.1%} of the eligible cohort),
  with 39 SLE and 39 healthy donors.
- Pilot ancestry quotas: SLE = {ancestry_quotas[SLE]}; healthy = {ancestry_quotas[CONTROL]}.
- Information-reference tier: {(pilot['pilot_tier'] == 'information_reference').sum()} donors.
- Metadata-diverse robustness tier: {(pilot['pilot_tier'] == 'robustness_maximin').sum()} donors.
- Sealed validation: {len(hidden)} donors ({(hidden['disease'] == SLE).sum()} SLE,
  {(hidden['disease'] == CONTROL).sum()} healthy).
- Nonprimary ancestries: {(~manifest['eligible_primary']).sum()} donors, reserved for
  supplementary analysis and not used in the primary optimization.

## Selection principle

Within each fixed disease--ancestry quota, 75% of the pilot was selected by a
technical information score: the average within-stratum percentile of usable
primary-state cells and raw UMI/cell. The remaining 25% was chosen by maximin
coverage over age, sex, processing-cohort mixture, cell yield, and depth. This
creates a high-information pilot without making it consist only of ideal samples.

The pilot is deliberately balanced 1:1 for estimating the condition direction.
Later disease MI calculations must use frozen equal group weights (or explicit
post-stratification), so the pilot sampling ratio is not mistaken for disease
prevalence.

## Lock

- Manifest SHA-256: `{summary['manifest_sha256']}`
- Input H5AD SHA-256: `{summary['input_sha256']}`
- Hidden donor RNA remains unavailable to model fitting and threshold selection.
- The role manifest must not be changed after observing MI, optimization, or
  biological-validation results.
"""
    (args.outdir / "STEP2_FREEZE_REPORT.md").write_text(report, encoding="utf-8")
    (args.outdir / "STEP2_STATUS.txt").write_text(status + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
