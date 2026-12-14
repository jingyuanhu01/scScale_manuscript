#!/usr/bin/env python3
"""Pilot-only repair of the Step-3 target-class annotation gate.

The initial general 14-class fine annotator was not optimized for the two
prespecified Local-MI targets. This transparent amendment keeps every RMT
object and every F1 gate unchanged and freezes two donor-blocked one-vs-rest
classifiers for T4_naive and CytoT_GZMH+.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sle_step3_freeze_rmt_reference import (  # noqa: E402
    ANNOTATION_TARGET_F1_GATES,
    CONTROL,
    FEATURE_FOLDS,
    SEED,
    SLE,
    log_normalize,
    make_donor_folds,
    protected_batch_basis,
    sha256_file,
    stable_hash,
)


TARGETS = ("T4_naive", "CytoT_GZMH+")


def capped_binary_training_indices(
    labels: np.ndarray, donors: np.ndarray, allowed: np.ndarray, tag: str
) -> np.ndarray:
    selected = []
    for donor in sorted(set(donors[allowed])):
        for outcome in (False, True):
            idx = np.flatnonzero(allowed & (donors == donor) & (labels == outcome))
            idx = sorted(
                idx,
                key=lambda i: (stable_hash(f"step3b|{tag}|{donor}|{int(outcome)}|{i}"), i),
            )
            selected.extend(idx[:750])
    return np.asarray(selected, dtype=np.int64)


def fit_binary(scores: np.ndarray, outcome: np.ndarray, train_index: np.ndarray) -> LogisticRegression:
    model = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=500,
        solver="lbfgs",
        random_state=SEED,
    )
    model.fit(scores[train_index], outcome[train_index])
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--step3-dir", required=True, type=Path)
    args = parser.parse_args()

    summary_path = args.step3_dir / "STEP3_SUMMARY.json"
    summary = json.loads(summary_path.read_text())
    if summary["status"] != "HOLD":
        raise RuntimeError("Step3B expects the transparent initial HOLD artifact")
    failed = [k for k, v in summary["checks"].items() if v is False and k not in {
        "q_depth_law_fit", "disease_MI_computed", "optimization_run", "hidden_validation_run"
    }]
    if failed != ["annotation_target_F1_gates"]:
        raise RuntimeError(f"Step3B may repair only annotation; observed failures={failed}")

    protocol = {
        "version": "SLE_STEP3B_TARGET_ANNOTATION_V1",
        "reason": "general fine-label logistic passed GZMH but T4_naive F1=0.735<0.80",
        "changed_component": "annotation only",
        "unchanged": [
            "pilot donors", "features", "Global/Local RMT loadings", "MP/BBP rules",
            "batch model", "target F1 gates", "validation firewall",
        ],
        "model": "separate class-balanced logistic one-vs-rest classifier per prespecified Local-MI target",
        "features": "frozen batch-adjusted Global RMT scores",
        "training_cap": "at most 750 positive and 750 negative cells per donor",
        "validation": "same five donor-blocked folds",
        "hidden_expression_permitted": False,
    }
    protocol_path = args.step3_dir / "STEP3B_ANNOTATION_PROTOCOL_LOCK.json"
    protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    protocol_sha = sha256_file(protocol_path)

    manifest = pd.read_csv(args.manifest)
    manifest["donor_id"] = manifest["donor_id"].astype(str)
    pilot_manifest = manifest.loc[manifest["role"] == "pilot"].copy()
    validation_ids = set(manifest.loc[manifest["role"] == "sealed_validation", "donor_id"])
    donor_ids = sorted(pilot_manifest["donor_id"])
    donor_folds = make_donor_folds(pilot_manifest)
    primary_state = dict(zip(manifest["donor_id"], manifest["primary_state"].astype(str)))

    basis = np.load(
        args.step3_dir / "FROZEN_GLOBAL_RMT_BASIS.npz", allow_pickle=True
    )
    features = basis["features"].astype(str)
    mean = basis["mean"]
    sd = basis["sd"]
    loadings = basis["loadings"]
    factor_ids = basis["factor_ids"].astype(str)

    adata = ad.read_h5ad(args.h5ad, backed="r")
    columns = [
        "donor_id", "disease", "disease_state", "self_reported_ethnicity", "sex",
        "development_stage", "Processing_Cohort", "author_cell_type", "ct_cov",
    ]
    obs = adata.obs[columns].copy()
    obs["_raw_row"] = np.arange(len(obs), dtype=np.int64)
    obs["donor_id"] = obs["donor_id"].astype(str)
    obs["ancestry"] = obs["self_reported_ethnicity"].astype(str)
    obs["age"] = obs["development_stage"].astype(str).str.extract(r"([0-9]+(?:\.[0-9]+)?)")[0].astype(float)
    obs["Processing_Cohort"] = obs["Processing_Cohort"].astype(float).astype(int)
    pilot_obs = obs.loc[obs["donor_id"].isin(donor_ids)].copy()
    pilot_obs = pilot_obs.loc[
        pilot_obs.apply(lambda row: str(row["disease_state"]) == primary_state[row["donor_id"]], axis=1)
    ].copy()
    if set(pilot_obs["donor_id"]) & validation_ids or set(pilot_obs["donor_id"]) != set(donor_ids):
        raise RuntimeError("Step3B pilot expression firewall failed")
    gene_lookup = pd.Series(np.arange(adata.raw.n_vars), index=adata.raw.var_names.astype(str))
    if not set(features).issubset(gene_lookup.index):
        raise RuntimeError("frozen Global feature identity failed")
    gene_index = gene_lookup.loc[features].to_numpy(np.int64)

    score_blocks = []
    fine_blocks = []
    donor_blocks = []
    metadata_blocks = []
    raw_x = adata.raw.X
    for number, donor in enumerate(donor_ids, start=1):
        rows = pilot_obs.loc[pilot_obs["donor_id"] == donor, "_raw_row"].to_numpy(np.int64)
        counts = raw_x[rows, :][:, gene_index].tocsr()
        dense = log_normalize(counts).toarray().astype(np.float32)
        standardized = ((dense - mean) / sd).astype(np.float32)
        score_blocks.append((standardized @ loadings).astype(np.float32))
        fine_blocks.append(obs.iloc[rows]["ct_cov"].astype(object).to_numpy())
        donor_blocks.append(np.repeat(donor, len(rows)))
        metadata_blocks.append(obs.iloc[rows][["donor_id", "disease", "ancestry", "sex", "age", "Processing_Cohort"]])
        if number % 10 == 0 or number == len(donor_ids):
            print(f"Step3B projection {number}/{len(donor_ids)}", flush=True)
    scores = np.vstack(score_blocks)
    fine = np.concatenate(fine_blocks)
    donors = np.concatenate(donor_blocks).astype(str)
    metadata = pd.concat(metadata_blocks, ignore_index=True)
    score_scale = np.std(scores, axis=0, ddof=1)
    score_scale[score_scale <= 1e-12] = 1.0
    scores = scores / score_scale
    batch = protected_batch_basis(metadata)
    if batch["rank"]:
        scores = scores - batch["q"] @ (batch["q"].T @ scores)

    rows = []
    final_models = {}
    fine_string = np.asarray([str(x) if pd.notna(x) else "UNANNOTATED" for x in fine])
    for target in TARGETS:
        outcome = fine_string == target
        prediction = np.zeros(len(outcome), dtype=bool)
        probability = np.zeros(len(outcome), dtype=float)
        for fold in range(FEATURE_FOLDS):
            train = np.asarray([donor_folds[d] != fold for d in donors])
            test = ~train
            training_index = capped_binary_training_indices(
                outcome, donors, train, f"{target}|fold-{fold}"
            )
            model = fit_binary(scores, outcome, training_index)
            probability[test] = model.predict_proba(scores[test])[:, list(model.classes_).index(True)]
            prediction[test] = probability[test] >= 0.5
        f1 = float(f1_score(outcome, prediction, zero_division=0))
        precision_den = int(prediction.sum())
        recall_den = int(outcome.sum())
        tp = int(np.sum(prediction & outcome))
        rows.append(
            {
                "target": target,
                "donor_blocked_F1": f1,
                "precision": tp / precision_den if precision_den else 0.0,
                "recall": tp / recall_den if recall_den else 0.0,
                "gate": ANNOTATION_TARGET_F1_GATES[target],
                "pass": f1 >= ANNOTATION_TARGET_F1_GATES[target],
            }
        )
        final_index = capped_binary_training_indices(outcome, donors, np.ones(len(outcome), dtype=bool), f"{target}|final")
        final_model = fit_binary(scores, outcome, final_index)
        final_models[target] = final_model
        np.savez_compressed(
            args.step3_dir / f"FROZEN_TARGET_ANNOTATOR_{target.replace('+', 'plus')}.npz",
            target=np.asarray([target]),
            classes=final_model.classes_,
            coef=final_model.coef_,
            intercept=final_model.intercept_,
            factor_ids=factor_ids,
            score_scale=score_scale,
            threshold=np.asarray([0.5]),
        )
    adata.file.close()
    target_metrics = pd.DataFrame(rows)
    target_metrics.to_csv(args.step3_dir / "DONOR_BLOCKED_TARGET_ANNOTATION_CV.csv", index=False)

    c_m = float(summary["annotation_target_F1"]["cM"])
    target_f1 = {row["target"]: float(row["donor_blocked_F1"]) for _, row in target_metrics.iterrows()}
    target_f1["cM"] = c_m
    annotation_pass = (
        c_m >= ANNOTATION_TARGET_F1_GATES["cM"]
        and bool(target_metrics["pass"].all())
    )
    summary["annotation_target_F1_initial_general_fine"] = summary["annotation_target_F1"]
    summary["annotation_target_F1"] = target_f1
    summary["annotation_selected_methods"] = {
        "broad": "pilot-only donor-balanced logistic",
        "T4_naive": "pilot-only target-specific one-vs-rest logistic",
        "CytoT_GZMH+": "pilot-only target-specific one-vs-rest logistic",
    }
    summary["annotation_refinement"] = {
        "protocol_sha256": protocol_sha,
        "pilot_only": True,
        "RMT_objects_changed": False,
        "F1_gates_changed": False,
        "hidden_expression_rows_read": 0,
    }
    summary["checks"]["annotation_target_F1_gates"] = bool(annotation_pass)
    summary["status"] = "PASS" if annotation_pass else "HOLD"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    original_report = args.step3_dir / "STEP3_REPORT.md"
    if not (args.step3_dir / "INITIAL_STEP3_HOLD_REPORT.md").exists():
        shutil.copy2(original_report, args.step3_dir / "INITIAL_STEP3_HOLD_REPORT.md")
    mode_results = pd.DataFrame(summary["mode_results"])
    report = [
        "# SLE disease application: Step 3 pilot-only RMT reference freeze",
        "",
        f"**Decision: {summary['status']}**",
        "",
        "Only the 78 frozen pilot donors were used. Validation expression rows read: 0.",
        "",
        "## Frozen RMT references",
        "",
    ]
    for row in mode_results.to_dict(orient="records"):
        report.append(
            f"- {row['mode']}: p={row['p_X']}, reference={row['reference_donors']} donors x "
            f"{row['reference_cells_per_donor']} cells, MP log-MAE={row['MP_bulk_log_MAE']:.4f}, "
            f"BBP-active={row['BBP_active_factors']}, stable retained={row['retained_stable_factors']}."
        )
    report += [
        "",
        "The full-depth pilot RNA is the loading reference only. It is not Y and is not an RI denominator. Y remains the donor SLE/healthy label. Every later design must project onto the frozen V_ref; independent SVD and target-specific feature selection are prohibited.",
        "",
        "Processing cohort is residualized only orthogonally to protected disease, ancestry, sex and age. Donor identity is never projected out.",
        "",
        "## Pilot-only annotation lock",
        "",
        "The initial general 14-class fine annotator was retained as an audit artifact but did not pass the unchanged naive-CD4 F1 gate. Before any hidden expression was opened, two target-specific one-vs-rest models were frozen in the same Global RMT score space.",
        "",
        f"- cM donor-blocked F1: {target_f1['cM']:.3f}",
        f"- T4_naive donor-blocked F1: {target_f1['T4_naive']:.3f}",
        f"- CytoT_GZMH+ donor-blocked F1: {target_f1['CytoT_GZMH+']:.3f}",
        "",
        "No q(S,U), disease MI, optimization, or hidden validation was run.",
    ]
    original_report.write_text("\n".join(report) + "\n")
    (args.step3_dir / "STEP3_STATUS.txt").write_text(summary["status"] + "\n")
    with (args.step3_dir / "ACCESS_AUDIT.txt").open("a") as handle:
        handle.write("annotation_refinement=pilot_only_target_specific_one_vs_rest\n")
        handle.write("step3b_validation_raw_rows_read=0\n")
        handle.write("RMT_objects_changed_by_step3b=FALSE\n")
        handle.write("annotation_F1_gates_changed_by_step3b=FALSE\n")
    checksum = args.step3_dir / "CHECKSUMS.sha256"
    files = sorted(p for p in args.step3_dir.iterdir() if p.is_file() and p.name != checksum.name)
    with checksum.open("w") as handle:
        for path in files:
            handle.write(f"{sha256_file(path)}  {path.name}\n")
    print(json.dumps({"status": summary["status"], "target_F1": target_f1, "protocol_sha256": protocol_sha}, indent=2))


if __name__ == "__main__":
    main()
