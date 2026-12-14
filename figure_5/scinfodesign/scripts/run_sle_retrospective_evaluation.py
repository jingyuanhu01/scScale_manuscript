#!/usr/bin/env python3
"""Retrospective biological preservation on all 256 eligible donors.

The design is frozen before outcome evaluation. Pilot donors are included and
are thinned identically; this is explicitly not independent validation.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from run_sle_step4_q_depth_law import stable_hash
from run_sle_step5_disease_mi import MODE_FILES, MODE_LABELS
from run_sle_step9_one_time_validation import (
    CELL_ORDER_SEED, CELL_TYPES_S3, DISPLAY, THINNING_SEED,
    log, project_mean, pseudobulk_logcpm, sha256, thin_union,
)
from sle_step9_validation_core import (
    dataset_specs, process_pilot_module_reference, reconstruct_pilot_models,
)
from sle_step9_validation_analysis import analyze_validation


from sle_pilot_crossfit import select_target
from sle_gene_mapping import resolve_genes

def finalize_retrospective(args, realization, target, selected):
    out = args.outdir
    summary = json.loads((out/"STEP9_SUMMARY.json").read_text())
    primary = realization.loc[realization.dataset_id.eq("D_PRIMARY_SELECTED")]
    summary.update({
        "status": "RETROSPECTIVE_256_EVALUATION_COMPLETE",
        "evaluation_classification": "retrospective within-study biological preservation",
        "preregistered_validation": False, "independent_validation": False,
        "target_donors": len(target), "pilot_donors_in_evaluation": int(target.role.eq("pilot").sum()),
        "cell_capacity_shortfall_donors": int(primary.under_cell_capacity.sum()),
        "under_depth_donors": int(primary.under_depth.sum()),
        "R_raw_GEX_read_pairs_per_cell": selected["R_raw_GEX_read_pairs_per_cell"],
        "total_raw_GEX_read_pairs": selected["total_raw_GEX_read_pairs"],
    })
    summary["primary_design"]["S"] = int(selected["S_cells_per_donor"])
    mapping = pd.read_csv(out/"FROZEN_S3_GENE_AVAILABILITY.csv")
    summary["gene_mapping"] = {"nominal_genes": len(mapping),
        "mapped_genes": int(mapping.available_in_public_raw_counts.sum()),
        "HGNC_reference_sha256": sha256(args.hgnc_table)}
    (out/"STEP9_SUMMARY.json").write_text(json.dumps(summary, indent=2)+"\n")
    (out/"STEP9_STATUS.txt").write_text(summary["status"]+"\n")
    target.to_csv(out/"TARGET_DONORS.csv", index=False)
    (out/"ACCESS_AUDIT.txt").write_text(
        "target_scope=256_eligible_donors_including_78_pilot\n"
        "independent_validation=FALSE\npilot_training_set_changed=FALSE\n"
        "pilot_donors_thinned_by_same_rule=TRUE\n"
        "design_or_threshold_retuned_using_biology=FALSE\n"
        "published_cell_annotations_reused=TRUE\n"
        "RI=retrospective_regularized_covariance_plugin_not_classifier_accuracy\n")
    de = summary["DE302"]
    report = [
        "# SLE retrospective biological preservation", "",
        f"Target: {len(target)} eligible donors, including 78 pilot donors.",
        "The full and reduced datasets contain the same donors. Published cell labels are retained.",
        "The design was fixed before this evaluation; no independent-validation claim is made.", "",
        f"Design: {selected['S_cells_per_donor']} cells/donor; "
        f"{selected['U_UMI_per_cell']:.3f} target UMI/cell; "
        f"{selected['R_raw_GEX_read_pairs_per_cell']:.3f} raw GEX read pairs/cell.",
        f"Budget B=M*S*R: {selected['total_raw_GEX_read_pairs']:.3f} raw GEX read pairs.",
        f"Biological directions: {summary['sentinel_directions_selected']}/{summary['sentinel_directions_total']}.",
        f"Gene mapping: {summary['gene_mapping']['mapped_genes']}/{len(mapping)} genes.",
        f"Paired effect correlation: {de['effect_correlation_selected_vs_full']:.6f}; "
        f"sign agreement: {de['sign_concordance_selected_vs_full']:.6f}; "
        f"valid paired effects: {de['valid_paired_entries']}.", "",
        "RI uses the same regularized multivariate quadratic information proxy on both sides.",
        "The empirical side is a descriptive covariance plug-in estimate, not an unbiased "
        "independent prediction test; bootstrap intervals do not remove plug-in bias.",
        f"Separate fixed-classifier AUC: full={summary['classifier_AUC_full']:.6f}, "
        f"reduced={summary['classifier_AUC_selected']:.6f}. These overlap pilot training donors.",
        "Capacity and depth shortfalls are retained and flagged, not removed.",
    ]
    (out/"STEP9_REPORT.md").write_text("\n".join(report)+"\n")
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "CHECKSUMS.sha256")
    (out/"CHECKSUMS.sha256").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in files))

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--step3-dir", required=True, type=Path)
    parser.add_argument("--step4-dir", required=True, type=Path)
    parser.add_argument("--step5-dir", required=True, type=Path)
    parser.add_argument("--step8-dir", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--design-json", required=True, type=Path)
    parser.add_argument("--hgnc-table", required=True, type=Path)
    args = parser.parse_args()
    args.target_scope = "all_eligible"
    args.information_estimator = "multivariate_plugin"
    design = json.loads(args.design_json.read_text())
    if design["status"] != "PASS_RETROSPECTIVE_256_OPTIMIZATION":
        raise RuntimeError("corrected optimization must pass before biological evaluation")
    inputs = {"manifest": args.manifest, "step3_summary": args.step3_dir/"STEP3_SUMMARY.json",
              "step4_parameters": args.step4_dir/"Q_MODEL_PARAMETERS.csv",
              "step5_summary": args.step5_dir/"STEP5_SUMMARY.json"}
    for key, path in inputs.items():
        if design["input_checksums"][key] != sha256(path):
            raise RuntimeError(f"design/evaluation input mismatch: {key}")
    selected = design["selected_design"]
    S_STAR = int(selected["S_cells_per_donor"])
    U_STAR = float(selected["U_UMI_per_cell"])
    R_STAR = float(selected["R_raw_GEX_read_pairs_per_cell"])
    M = int(selected["target_donors_M"])
    if M != 256:
        raise RuntimeError("design must target 256 donors")
    if args.outdir.exists() and any(args.outdir.iterdir()):
        raise RuntimeError("immutable Step 9 output directory is not empty")
    args.outdir.mkdir(parents=True, exist_ok=True)

    step8 = json.loads((args.step8_dir / "STEP8_PROTOCOL_LOCK.json").read_text())
    if step8["version"] != "SLE_STEP8_VALIDATION_PROTOCOL_V2_DESCRIPTIVE":
        raise RuntimeError("Step-8 V2 protocol is not frozen")
    manifest = pd.read_csv(args.manifest, dtype={"donor_id": str})
    pilot = manifest.loc[manifest["role"] == "pilot"].copy().sort_values("donor_id").reset_index(drop=True)
    target = select_target(manifest, "all_eligible")
    if len(pilot) != 78 or len(target) != M:
        raise RuntimeError("donor firewall failed")
    contract = pd.read_csv(args.step8_dir / "VALIDATION_DATASET_CONTRACT.csv")
    contract = contract.loc[contract["dataset_id"].isin([
        "D_PRIMARY_SELECTED", "C_FULL_CELLS_FULL_RNA"
    ])].copy()
    primary_mask = contract["dataset_id"].eq("D_PRIMARY_SELECTED")
    contract.loc[primary_mask, "role"] = "posthoc_reads_aware_design"
    contract.loc[primary_mask, "S_nominal"] = S_STAR
    contract.loc[primary_mask, "U_nominal"] = U_STAR
    contract.loc[primary_mask, "resource_per_donor_UMI"] = S_STAR * U_STAR
    neighborhood = pd.DataFrame(columns=["S", "U", "role"])
    specs = dataset_specs(contract, neighborhood, S_STAR, U_STAR)
    table_s3 = pd.read_csv(args.step8_dir / "FROZEN_ORIGINAL_TABLE_S3_DE_MODULES.csv")
    if len(table_s3) != 302:
        raise RuntimeError("frozen Table S3 contract failed")

    execution = {
        "version": "SLE_RETROSPECTIVE_256_EVALUATION_V2",
        "step8_version": step8["version"],
        "status_at_start": "POSTHOC_AFTER_ORIGINAL_ONE_TIME_REVEAL",
        "preregistered_validation": False,
        "evaluation_classification": "retrospective within-study biological preservation",
        "pilot_donors_in_evaluation": 78,
        "independent_validation": False,
        "target_donors": M,
        "primary_design": {"S": S_STAR, "U": U_STAR, "R": R_STAR},
        "cell_order_seed": CELL_ORDER_SEED,
        "thinning_seed": THINNING_SEED,
        "local_lt5_rule": "keep donor and abundance; set class-factor reliability to zero",
        "model_refit_permitted": False,
        "threshold_change_permitted": False,
        "endpoint_change_permitted": False,
        "hard_outcome_margin": None,
        "input_checksums": {
            "design": sha256(args.design_json),
            "hgnc_reference": sha256(args.hgnc_table),
            "step5_summary": sha256(args.step5_dir / "STEP5_SUMMARY.json"),
            "h5ad": sha256(args.h5ad),
            "manifest": sha256(args.manifest),
            "step8_lock": sha256(args.step8_dir / "STEP8_PROTOCOL_LOCK.json"),
            "dataset_contract": sha256(args.step8_dir / "VALIDATION_DATASET_CONTRACT.csv"),
            "endpoint_contract": sha256(args.step8_dir / "FROZEN_BIOLOGICAL_ENDPOINTS.csv"),
            "table_s3": sha256(args.step8_dir / "FROZEN_ORIGINAL_TABLE_S3_DE_MODULES.csv"),
        },
    }
    (args.outdir / "STEP9_EXECUTION_LOCK.json").write_text(json.dumps(execution, indent=2, sort_keys=True) + "\n")

    pilot_models, age_mean, age_sd, nuisance_keep, nuisance_names = reconstruct_pilot_models(manifest, args.step5_dir)
    q_parameters = pd.read_csv(args.step4_dir / "Q_MODEL_PARAMETERS.csv")
    q_parameters = q_parameters.loc[q_parameters["downstream_eligible"].astype(bool)].copy()

    log("POSTHOC EVALUATION: reopening the previously revealed expression matrix")
    adata = ad.read_h5ad(args.h5ad, backed="r")
    obs = adata.obs[["donor_id", "disease_state", "ct_cov", "author_cell_type"]].copy()
    obs["donor_id"] = obs["donor_id"].astype(str)
    obs["raw_row"] = np.arange(len(obs), dtype=np.int64)
    obs["cell_id"] = np.asarray(adata.obs_names.astype(str))
    raw_names = np.asarray(adata.raw.var_names.astype(str))
    raw_lookup = {gene: j for j, gene in enumerate(raw_names)}
    s3_genes = table_s3["gene"].astype(str).to_numpy()
    mapping = resolve_genes(adata.raw.var, s3_genes, args.hgnc_table)
    s3_available = mapping["available_in_public_raw_counts"].to_numpy(bool)
    s3_raw_index = mapping.loc[s3_available, "raw_index"].to_numpy(np.int64)
    mapping.to_csv(args.outdir / "FROZEN_S3_GENE_AVAILABILITY.csv", index=False)

    basis = {}
    union_raw = set(s3_raw_index.tolist())
    for mode, filename in MODE_FILES.items():
        payload = np.load(args.step3_dir / filename, allow_pickle=True)
        eligible = q_parameters.loc[q_parameters["mode"] == mode, "factor_id"].astype(str).to_numpy()
        all_ids = payload["factor_ids"].astype(str)
        positions = np.asarray([int(np.flatnonzero(all_ids == x)[0]) for x in eligible])
        features = payload["features"].astype(str)
        union_raw.update(raw_lookup[x] for x in features)
        basis[mode] = {
            "features": features,
            "mean": payload["mean"].astype(float),
            "sd": payload["sd"].astype(float),
            "loadings": payload["loadings"][:, positions].astype(float),
            "factor_ids": eligible,
        }
    union_raw_index = np.asarray(sorted(union_raw), dtype=np.int64)
    union_lookup = {raw_index: j for j, raw_index in enumerate(union_raw_index)}
    s3_union_pos = np.asarray([union_lookup[x] for x in s3_raw_index], dtype=np.int64)
    for mode in basis:
        basis[mode]["union_pos"] = np.asarray([union_lookup[raw_lookup[x]] for x in basis[mode]["features"]], dtype=np.int64)

    log("Building the pilot-only module standardization reference")
    available_mean, available_sd = process_pilot_module_reference(adata, obs, pilot, s3_raw_index)
    module_mean = np.full(len(s3_genes), np.nan)
    module_sd = np.full(len(s3_genes), np.nan)
    module_mean[s3_available] = available_mean
    module_sd[s3_available] = available_sd
    pd.DataFrame({"gene": s3_genes, "pilot_cM_logCPM_mean": module_mean, "pilot_cM_logCPM_sd": module_sd}).to_csv(
        args.outdir / "PILOT_FROZEN_MODULE_STANDARDIZATION.csv", index=False
    )

    dataset_ids = [str(x["dataset_id"]) for x in specs]
    donor_ids = target["donor_id"].astype(str).to_numpy()
    factor_mean = {
        dataset: {mode: np.full((M, len(basis[mode]["factor_ids"])), np.nan) for mode in MODE_FILES}
        for dataset in dataset_ids
    }
    factor_cells = {dataset: {mode: np.zeros(M, dtype=int) for mode in MODE_FILES} for dataset in dataset_ids}
    abundance = {dataset: {mode: np.zeros(M, dtype=float) for mode in MODE_FILES} for dataset in dataset_ids}
    gene_matrix = {
        dataset: {cell_type: np.full((M, len(s3_genes)), np.nan, dtype=np.float32) for cell_type in CELL_TYPES_S3}
        for dataset in dataset_ids
    }
    realization_rows = []

    primary_state = dict(zip(target["donor_id"].astype(str), target["primary_state"].astype(str)))
    log(f"Materializing {len(specs)} post-hoc datasets for {M} eligible donors including pilot")
    for donor_number, donor in enumerate(donor_ids, start=1):
        donor_obs = obs.loc[(obs["donor_id"] == donor) & (obs["disease_state"].astype(str) == primary_state[donor])].copy()
        donor_obs = donor_obs.sort_values("raw_row")
        order = np.asarray(
            sorted(range(len(donor_obs)), key=lambda i: (stable_hash(f"{CELL_ORDER_SEED}|{donor}|{donor_obs.iloc[i]['cell_id']}"), str(donor_obs.iloc[i]["cell_id"]))),
            dtype=int,
        )
        donor_obs = donor_obs.iloc[order].reset_index(drop=True)
        rows = donor_obs["raw_row"].to_numpy(np.int64)
        raw = adata.raw.X[rows, :].tocsr()
        full_library = np.asarray(raw.sum(axis=1)).ravel().astype(float)
        if np.any(full_library <= 0):
            raise RuntimeError(f"zero-library target cell for donor {donor}")
        union = raw[:, union_raw_index].tocsr()
        del raw

        for spec in specs:
            dataset = str(spec["dataset_id"])
            s = spec["S"]
            requested_cells = len(donor_obs) if s is None else int(s)
            take = min(requested_cells, len(donor_obs))
            under_cell_capacity = bool(s is not None and take < requested_cells)
            current_obs = donor_obs.iloc[:take]
            current_union = union[:take].tocsr()
            current_full_library = full_library[:take]
            full_mean_depth = float(current_full_library.mean())
            target_u = spec["U"]
            p = 1.0 if target_u is None else min(1.0, float(target_u) / full_mean_depth)
            seed = int((THINNING_SEED + stable_hash(f"{dataset}|{donor}")) % (2**32 - 1))
            counts, library = thin_union(current_union, current_full_library, p, seed)
            achieved = float(library.mean())

            for mode, (column, label) in MODE_LABELS.items():
                mask = np.ones(take, bool) if column is None else current_obs[column].astype(str).to_numpy() == label
                n = int(mask.sum())
                factor_cells[dataset][mode][donor_number - 1] = n
                abundance[dataset][mode][donor_number - 1] = n / take
                if n:
                    b = basis[mode]
                    factor_mean[dataset][mode][donor_number - 1] = project_mean(
                        counts[mask].tocsr(), library[mask], b["union_pos"], b["mean"], b["sd"], b["loadings"]
                    )
            author = current_obs["author_cell_type"].astype(str).to_numpy()
            for cell_type in CELL_TYPES_S3:
                gene_matrix[dataset][cell_type][donor_number - 1, s3_available] = pseudobulk_logcpm(
                    counts, library, author == cell_type, s3_union_pos
                )
            realization_rows.append(
                {
                    "dataset_id": dataset, "role": spec["role"], "donor_id": donor,
                    "cells": take, "target_S": s, "target_U": target_u,
                    "under_cell_capacity": under_cell_capacity,
                    "full_mean_UMI_selected_cells": full_mean_depth,
                    "thinning_probability": p, "achieved_mean_UMI": achieved,
                    "under_depth": bool(target_u is not None and p >= 1.0 - 1e-15),
                    "cells_T4_naive": factor_cells[dataset]["local_T4_naive"][donor_number - 1],
                    "cells_CytoT_GZMHplus": factor_cells[dataset]["local_CytoT_GZMHplus"][donor_number - 1],
                    "cells_cM": factor_cells[dataset]["local_cM"][donor_number - 1],
                }
            )
            del counts, library
        del union, full_library
        gc.collect()
        if donor_number % 5 == 0 or donor_number == M:
            log(f"retrospective realization: {donor_number}/{M} donors")

    adata.file.close()
    realization = pd.DataFrame(realization_rows)
    realization.to_csv(args.outdir / "DATASET_REALIZATION_BY_DONOR.csv", index=False)

    log("All paired datasets materialized; calculating retrospective biological outputs")
    analyze_validation(
        manifest=manifest, target=target, specs=specs, basis=basis,
        pilot_models=pilot_models, age_mean=age_mean, age_sd=age_sd,
        nuisance_keep=nuisance_keep, nuisance_names=nuisance_names,
        factor_mean=factor_mean, factor_cells=factor_cells, abundance=abundance,
        gene_matrix=gene_matrix, table_s3=table_s3, module_mean=module_mean,
        module_sd=module_sd, realization=realization, args=args,
    )
    finalize_retrospective(args, realization, target, selected)


if __name__ == "__main__":
    main()
