#!/usr/bin/env python3
"""Nested donor calibration for the pilot-only CellTypist-style annotator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import f1_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sle_step3_freeze_rmt_reference import (  # noqa: E402
    ANNOTATION_TARGET_F1_GATES,
    FEATURE_FOLDS,
    log_normalize,
    make_donor_folds,
    sha256_file,
)
from run_sle_step3c_celltypist_style_annotation import (  # noqa: E402
    TARGETS,
    make_model,
    training_indices,
)


ALPHA = 1e-5


def calibrated_threshold(y: np.ndarray, probability: np.ndarray) -> tuple[float, float]:
    precision, recall, threshold = precision_recall_curve(y, probability)
    if not len(threshold):
        return 0.5, 0.0
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-12
    )
    best = np.flatnonzero(f1 >= np.max(f1) - 1e-12)
    index = min(best, key=lambda i: (abs(float(threshold[i]) - 0.5), i))
    return float(np.clip(threshold[index], 0.05, 0.99)), float(f1[index])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--step3-dir", required=True, type=Path)
    args = parser.parse_args()

    summary_path = args.step3_dir / "STEP3_SUMMARY.json"
    summary = json.loads(summary_path.read_text())
    if summary["status"] != "HOLD":
        raise RuntimeError("Step3D requires a pilot-only annotation HOLD")
    if not summary["checks"]["all_four_MP_bulk_gates"]:
        raise RuntimeError("Step3D cannot repair an RMT failure")

    protocol = {
        "version": "SLE_STEP3D_NESTED_THRESHOLD_V1",
        "diagnosis": "fixed 0.5 threshold had high recall but low precision after balanced training",
        "model": "unchanged frozen-gene CellTypist-style sparse linear logistic",
        "alpha": ALPHA,
        "outer_folds": 5,
        "calibration_rule": "for outer fold j, fold (j+1) mod 5 calibrates threshold and the other three folds train",
        "threshold_objective": "maximum calibration-fold F1, constrained to [0.05,0.99]",
        "reported_metric": "pooled predictions on five untouched outer donor folds",
        "final_threshold": "median of five outer-fold calibration thresholds",
        "unchanged": [
            "pilot donors", "features", "Global/Local RMT objects", "MP/BBP",
            "annotation F1 gates", "hidden firewall",
        ],
        "hidden_expression_rows_permitted": 0,
    }
    protocol_path = args.step3_dir / "STEP3D_NESTED_CALIBRATION_PROTOCOL_LOCK.json"
    protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    protocol_sha = sha256_file(protocol_path)

    manifest = pd.read_csv(args.manifest)
    manifest["donor_id"] = manifest["donor_id"].astype(str)
    pilot_manifest = manifest.loc[manifest["role"] == "pilot"].copy()
    validation_ids = set(manifest.loc[manifest["role"] == "sealed_validation", "donor_id"])
    donor_ids = sorted(pilot_manifest["donor_id"])
    donor_folds = make_donor_folds(pilot_manifest)
    primary_state = dict(zip(manifest["donor_id"], manifest["primary_state"].astype(str)))

    basis = np.load(args.step3_dir / "FROZEN_GLOBAL_RMT_BASIS.npz", allow_pickle=True)
    feature_ids = basis["features"].astype(str)
    feature_symbols = basis["feature_symbols"].astype(str)
    feature_sd = np.asarray(basis["sd"], dtype=np.float64)
    adata = ad.read_h5ad(args.h5ad, backed="r")
    obs = adata.obs[["donor_id", "disease_state", "Processing_Cohort", "ct_cov"]].copy()
    obs["_raw_row"] = np.arange(len(obs), dtype=np.int64)
    obs["donor_id"] = obs["donor_id"].astype(str)
    pilot_obs = obs.loc[obs["donor_id"].isin(donor_ids)].copy()
    pilot_obs = pilot_obs.loc[
        pilot_obs.apply(
            lambda row: str(row["disease_state"]) == primary_state[row["donor_id"]],
            axis=1,
        )
    ].copy()
    if set(pilot_obs["donor_id"]) & validation_ids or set(pilot_obs["donor_id"]) != set(donor_ids):
        raise RuntimeError("Step3D pilot-expression firewall failed")
    lookup = pd.Series(np.arange(adata.raw.n_vars), index=adata.raw.var_names.astype(str))
    feature_index = lookup.loc[feature_ids].to_numpy(np.int64)

    x_blocks = []
    fine_blocks = []
    donor_blocks = []
    cohort_blocks = []
    for number, donor in enumerate(donor_ids, start=1):
        rows = pilot_obs.loc[pilot_obs["donor_id"] == donor, "_raw_row"].to_numpy(np.int64)
        counts = adata.raw.X[rows, :][:, feature_index].tocsr()
        normalized = log_normalize(counts).multiply(1.0 / feature_sd).tocsr()
        x_blocks.append(normalized)
        labels = obs.iloc[rows]["ct_cov"].astype(object).to_numpy()
        fine_blocks.append(np.asarray([str(v) if pd.notna(v) else "UNANNOTATED" for v in labels]))
        donor_blocks.append(np.repeat(donor, len(rows)))
        cohort_blocks.append(obs.iloc[rows]["Processing_Cohort"].astype(float).astype(int).to_numpy())
        if number % 10 == 0 or number == len(donor_ids):
            print(f"Step3D sparse extraction {number}/{len(donor_ids)}", flush=True)
    x = sp.vstack(x_blocks, format="csr")
    fine = np.concatenate(fine_blocks)
    donors = np.concatenate(donor_blocks).astype(str)
    cohorts = np.concatenate(cohort_blocks)
    x = sp.hstack(
        [x, sp.csr_matrix(np.column_stack([(cohorts == level).astype(np.float32) for level in (1, 2, 3, 4)]))],
        format="csr",
    )
    adata.file.close()

    fold_rows = []
    target_rows = []
    final_models = {}
    for target in TARGETS:
        outcome = fine == target
        prediction = np.zeros(len(outcome), dtype=bool)
        probability = np.zeros(len(outcome), dtype=float)
        thresholds = []
        for outer in range(FEATURE_FOLDS):
            calibration = (outer + 1) % FEATURE_FOLDS
            train = np.asarray(
                [donor_folds[d] not in {outer, calibration} for d in donors]
            )
            calibrate = np.asarray([donor_folds[d] == calibration for d in donors])
            test = np.asarray([donor_folds[d] == outer for d in donors])
            index = training_indices(
                target, fine, donors, train, f"nested|{target}|outer-{outer}"
            )
            model = make_model(ALPHA)
            model.fit(x[index], outcome[index])
            p_cal = model.predict_proba(x[calibrate])[:, 1]
            threshold, calibration_f1 = calibrated_threshold(outcome[calibrate], p_cal)
            p_test = model.predict_proba(x[test])[:, 1]
            probability[test] = p_test
            prediction[test] = p_test >= threshold
            thresholds.append(threshold)
            fold_rows.append(
                {
                    "target": target,
                    "outer_fold": outer,
                    "calibration_fold": calibration,
                    "training_folds": "|".join(map(str, sorted(set(range(FEATURE_FOLDS)) - {outer, calibration}))),
                    "threshold": threshold,
                    "calibration_F1": calibration_f1,
                    "outer_F1": float(f1_score(outcome[test], prediction[test], zero_division=0)),
                    "outer_cells": int(test.sum()),
                }
            )
        pooled_f1 = float(f1_score(outcome, prediction, zero_division=0))
        tp = int(np.sum(prediction & outcome))
        target_rows.append(
            {
                "target": target,
                "nested_donor_blocked_F1": pooled_f1,
                "precision": tp / int(prediction.sum()) if prediction.any() else 0.0,
                "recall": tp / int(outcome.sum()),
                "median_threshold": float(np.median(thresholds)),
                "minimum_fold_F1": float(
                    min(row["outer_F1"] for row in fold_rows if row["target"] == target)
                ),
                "gate": ANNOTATION_TARGET_F1_GATES[target],
                "pass": pooled_f1 >= ANNOTATION_TARGET_F1_GATES[target],
            }
        )
        final_index = training_indices(
            target, fine, donors, np.ones(len(outcome), dtype=bool), f"nested|{target}|final"
        )
        final_model = make_model(ALPHA)
        final_model.fit(x[final_index], outcome[final_index])
        final_threshold = float(np.median(thresholds))
        final_models[target] = (final_model, final_threshold)
        np.savez_compressed(
            args.step3_dir / f"FROZEN_NESTED_CALIBRATED_{target.replace('+', 'plus')}.npz",
            target=np.asarray([target]), feature_ids=feature_ids,
            feature_symbols=feature_symbols, feature_sd=feature_sd,
            cohort_levels=np.asarray([1, 2, 3, 4]), alpha=np.asarray([ALPHA]),
            threshold=np.asarray([final_threshold]), classes=final_model.classes_,
            coef=final_model.coef_, intercept=final_model.intercept_,
        )

    fold_table = pd.DataFrame(fold_rows)
    target_table = pd.DataFrame(target_rows)
    fold_table.to_csv(args.step3_dir / "NESTED_ANNOTATION_FOLD_AUDIT.csv", index=False)
    target_table.to_csv(args.step3_dir / "NESTED_ANNOTATION_TARGET_METRICS.csv", index=False)
    c_m = float(summary["annotation_target_F1_initial_general_fine"]["cM"] if "annotation_target_F1_initial_general_fine" in summary else summary["annotation_target_F1"]["cM"])
    target_f1 = {row["target"]: float(row["nested_donor_blocked_F1"]) for _, row in target_table.iterrows()}
    target_f1["cM"] = c_m
    passed = bool(target_table["pass"].all()) and c_m >= ANNOTATION_TARGET_F1_GATES["cM"]
    summary["annotation_target_F1_before_nested_calibration"] = summary["annotation_target_F1"]
    summary["annotation_target_F1"] = target_f1
    summary["annotation_selected_methods"] = {
        "cM": "pilot-only donor-balanced broad logistic in Global RMT scores",
        "T4_naive": "pilot-only CellTypist-style sparse linear with nested donor threshold calibration",
        "CytoT_GZMH+": "pilot-only CellTypist-style sparse linear with nested donor threshold calibration",
    }
    summary["annotation_nested_calibration"] = {
        "protocol_sha256": protocol_sha,
        "RMT_objects_changed": False,
        "F1_gates_changed": False,
        "validation_expression_rows_read": 0,
    }
    summary["checks"]["annotation_target_F1_gates"] = passed
    summary["status"] = "PASS" if passed else "HOLD"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    report_path = args.step3_dir / "STEP3_REPORT.md"
    mode_results = pd.DataFrame(summary["mode_results"])
    report = [
        "# SLE disease application: Step 3 pilot-only RMT reference freeze",
        "", f"**Decision: {summary['status']}**", "",
        "Only the 78 frozen pilot donors were used; validation expression rows read: 0.",
        "", "## Frozen RMT references", "",
    ]
    for row in mode_results.to_dict(orient="records"):
        report.append(
            f"- {row['mode']}: p={row['p_X']}, reference={row['reference_donors']} donors x "
            f"{row['reference_cells_per_donor']} cells, MP log-MAE={row['MP_bulk_log_MAE']:.4f}, "
            f"BBP-active={row['BBP_active_factors']}, stable retained={row['retained_stable_factors']}."
        )
    report += [
        "", "Full-depth pilot RNA is the loading reference only; Y remains the donor SLE/healthy label. All later designs must use the frozen transform and V_ref.",
        "", "Processing cohort is residualized only orthogonally to protected disease, ancestry, sex and age. Donor identity is never projected out.",
        "", "## Pilot-only annotation lock", "",
        "Target-specific sparse linear annotators use the frozen Global genes. Each reported prediction was made in an outer donor fold untouched by both model fitting and threshold calibration; a separate pilot donor fold selected the threshold.",
        "", f"- cM donor-blocked F1: {target_f1['cM']:.3f}",
        f"- T4_naive nested donor-blocked F1: {target_f1['T4_naive']:.3f}",
        f"- CytoT_GZMH+ nested donor-blocked F1: {target_f1['CytoT_GZMH+']:.3f}",
        "", "No q(S,U), disease MI, optimization, or hidden validation was run.",
    ]
    report_path.write_text("\n".join(report) + "\n")
    (args.step3_dir / "STEP3_STATUS.txt").write_text(summary["status"] + "\n")
    with (args.step3_dir / "ACCESS_AUDIT.txt").open("a") as handle:
        handle.write("annotation_threshold_calibration=nested_donor_fold\n")
        handle.write("step3d_validation_raw_rows_read=0\n")
        handle.write("RMT_objects_changed_by_step3d=FALSE\n")
        handle.write("annotation_F1_gates_changed_by_step3d=FALSE\n")
    checksum = args.step3_dir / "CHECKSUMS.sha256"
    files = sorted(path for path in args.step3_dir.iterdir() if path.is_file() and path.name != checksum.name)
    with checksum.open("w") as handle:
        for path in files:
            handle.write(f"{sha256_file(path)}  {path.name}\n")
    print(json.dumps({"status": summary["status"], "target_F1": target_f1, "protocol_sha256": protocol_sha}, indent=2))


if __name__ == "__main__":
    main()
