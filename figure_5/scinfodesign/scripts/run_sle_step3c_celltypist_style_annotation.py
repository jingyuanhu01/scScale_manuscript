#!/usr/bin/env python3
"""Pilot-only CellTypist-style target annotation for the SLE Step-3 lock.

This amendment changes no RMT object. It trains sparse linear one-vs-rest
models on the already frozen Global genes and evaluates them only with the
unchanged donor folds and F1 gates. Hidden expression remains sealed.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sle_step3_freeze_rmt_reference import (  # noqa: E402
    ANNOTATION_TARGET_F1_GATES,
    FEATURE_FOLDS,
    SEED,
    log_normalize,
    make_donor_folds,
    sha256_file,
    stable_hash,
)


TARGETS = ("T4_naive", "CytoT_GZMH+")
ALPHAS = (1e-4, 1e-5)
POSITIVE_CAP_PER_DONOR = 500
NEGATIVE_CAP_PER_DONOR_CLASS = 100


def training_indices(
    target: str,
    fine: np.ndarray,
    donors: np.ndarray,
    allowed: np.ndarray,
    tag: str,
) -> np.ndarray:
    picked = []
    outcome = fine == target
    for donor in sorted(set(donors[allowed])):
        pos = np.flatnonzero(allowed & (donors == donor) & outcome)
        pos = sorted(pos, key=lambda i: (stable_hash(f"{tag}|pos|{donor}|{i}"), i))
        picked.extend(pos[:POSITIVE_CAP_PER_DONOR])
        negative_labels = sorted(set(fine[allowed & (donors == donor) & ~outcome]))
        for label in negative_labels:
            neg = np.flatnonzero(
                allowed & (donors == donor) & ~outcome & (fine == label)
            )
            neg = sorted(
                neg,
                key=lambda i: (stable_hash(f"{tag}|neg|{donor}|{label}|{i}"), i),
            )
            picked.extend(neg[:NEGATIVE_CAP_PER_DONOR_CLASS])
    return np.asarray(picked, dtype=np.int64)


def make_model(alpha: float) -> SGDClassifier:
    return SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=alpha,
        class_weight="balanced",
        max_iter=300,
        tol=1e-4,
        average=True,
        random_state=SEED,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--step3-dir", required=True, type=Path)
    args = parser.parse_args()

    summary_path = args.step3_dir / "STEP3_SUMMARY.json"
    summary = json.loads(summary_path.read_text())
    if summary["status"] != "HOLD":
        raise RuntimeError("Step3C expects the corrected-RMT initial HOLD artifact")
    failed = [
        key
        for key, value in summary["checks"].items()
        if value is False
        and key
        not in {
            "q_depth_law_fit",
            "disease_MI_computed",
            "optimization_run",
            "hidden_validation_run",
        }
    ]
    if failed != ["annotation_target_F1_gates"]:
        raise RuntimeError(f"Step3C is permitted to repair annotation only: {failed}")

    protocol = {
        "version": "SLE_STEP3C_CELLTYPIST_STYLE_V1",
        "reason": "RMT bases passed; general 14-class factor annotator missed the unchanged T4_naive F1 gate",
        "model": "sparse linear one-vs-rest SGD logistic, CellTypist-style",
        "targets": list(TARGETS),
        "features": "unchanged frozen Global 2000-gene set",
        "alpha_candidates": list(ALPHAS),
        "selection": "largest minimum target F1 in the same five donor-blocked folds",
        "threshold": 0.5,
        "sampling": {
            "positive_cap_per_donor": POSITIVE_CAP_PER_DONOR,
            "negative_cap_per_donor_per_fine_class": NEGATIVE_CAP_PER_DONOR_CLASS,
        },
        "unchanged": [
            "pilot donors",
            "feature identities",
            "all Global/Local RMT objects",
            "MP/BBP rules",
            "batch-aware RMT model",
            "target F1 gates",
        ],
        "hidden_expression_rows_permitted": 0,
    }
    protocol_path = args.step3_dir / "STEP3C_ANNOTATION_PROTOCOL_LOCK.json"
    protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    protocol_sha = sha256_file(protocol_path)

    manifest = pd.read_csv(args.manifest)
    manifest["donor_id"] = manifest["donor_id"].astype(str)
    pilot_manifest = manifest.loc[manifest["role"] == "pilot"].copy()
    validation_ids = set(
        manifest.loc[manifest["role"] == "sealed_validation", "donor_id"]
    )
    donor_ids = sorted(pilot_manifest["donor_id"])
    donor_folds = make_donor_folds(pilot_manifest)
    primary_state = dict(
        zip(manifest["donor_id"], manifest["primary_state"].astype(str))
    )

    basis = np.load(
        args.step3_dir / "FROZEN_GLOBAL_RMT_BASIS.npz", allow_pickle=True
    )
    feature_ids = basis["features"].astype(str)
    feature_symbols = basis["feature_symbols"].astype(str)
    feature_sd = np.asarray(basis["sd"], dtype=np.float64)

    adata = ad.read_h5ad(args.h5ad, backed="r")
    columns = [
        "donor_id",
        "disease_state",
        "Processing_Cohort",
        "ct_cov",
    ]
    obs = adata.obs[columns].copy()
    obs["_raw_row"] = np.arange(len(obs), dtype=np.int64)
    obs["donor_id"] = obs["donor_id"].astype(str)
    pilot_obs = obs.loc[obs["donor_id"].isin(donor_ids)].copy()
    pilot_obs = pilot_obs.loc[
        pilot_obs.apply(
            lambda row: str(row["disease_state"])
            == primary_state[row["donor_id"]],
            axis=1,
        )
    ].copy()
    if (
        set(pilot_obs["donor_id"]) & validation_ids
        or set(pilot_obs["donor_id"]) != set(donor_ids)
    ):
        raise RuntimeError("Step3C pilot-expression firewall failed")

    lookup = pd.Series(
        np.arange(adata.raw.n_vars), index=adata.raw.var_names.astype(str)
    )
    if not set(feature_ids).issubset(lookup.index):
        raise RuntimeError("frozen feature identity failed")
    feature_index = lookup.loc[feature_ids].to_numpy(np.int64)
    x_blocks = []
    fine_blocks = []
    donor_blocks = []
    cohort_blocks = []
    raw_x = adata.raw.X
    inverse_sd = 1.0 / feature_sd
    for number, donor in enumerate(donor_ids, start=1):
        rows = pilot_obs.loc[
            pilot_obs["donor_id"] == donor, "_raw_row"
        ].to_numpy(np.int64)
        counts = raw_x[rows, :][:, feature_index].tocsr()
        normalized = log_normalize(counts)
        normalized = normalized.multiply(inverse_sd).tocsr()
        x_blocks.append(normalized)
        labels = obs.iloc[rows]["ct_cov"].astype(object).to_numpy()
        fine_blocks.append(
            np.asarray(
                [str(value) if pd.notna(value) else "UNANNOTATED" for value in labels]
            )
        )
        donor_blocks.append(np.repeat(donor, len(rows)))
        cohort_blocks.append(
            obs.iloc[rows]["Processing_Cohort"].astype(float).astype(int).to_numpy()
        )
        if number % 10 == 0 or number == len(donor_ids):
            print(f"Step3C sparse extraction {number}/{len(donor_ids)}", flush=True)
    x = sp.vstack(x_blocks, format="csr")
    fine = np.concatenate(fine_blocks)
    donors = np.concatenate(donor_blocks).astype(str)
    cohorts = np.concatenate(cohort_blocks)
    cohort_one_hot = sp.csr_matrix(
        np.column_stack([(cohorts == level).astype(np.float32) for level in (1, 2, 3, 4)])
    )
    x = sp.hstack([x, cohort_one_hot], format="csr")
    adata.file.close()

    metric_rows = []
    out_of_fold_predictions: dict[tuple[str, float], np.ndarray] = {}
    for alpha in ALPHAS:
        for target in TARGETS:
            outcome = fine == target
            prediction = np.zeros(len(outcome), dtype=bool)
            for fold in range(FEATURE_FOLDS):
                train = np.asarray([donor_folds[d] != fold for d in donors])
                test = ~train
                index = training_indices(
                    target, fine, donors, train, f"{target}|alpha-{alpha}|fold-{fold}"
                )
                model = make_model(alpha)
                model.fit(x[index], outcome[index])
                prediction[test] = model.predict_proba(x[test])[:, 1] >= 0.5
            out_of_fold_predictions[(target, alpha)] = prediction
            tp = int(np.sum(prediction & outcome))
            metric_rows.append(
                {
                    "alpha": alpha,
                    "target": target,
                    "donor_blocked_F1": float(
                        f1_score(outcome, prediction, zero_division=0)
                    ),
                    "precision": tp / int(prediction.sum()) if prediction.any() else 0.0,
                    "recall": tp / int(outcome.sum()),
                }
            )
    metrics = pd.DataFrame(metric_rows)
    alpha_summary = (
        metrics.groupby("alpha", observed=True)["donor_blocked_F1"]
        .agg(min_target_F1="min", mean_target_F1="mean")
        .reset_index()
        .sort_values(
            ["min_target_F1", "mean_target_F1", "alpha"],
            ascending=[False, False, False],
        )
    )
    selected_alpha = float(alpha_summary.iloc[0]["alpha"])
    metrics["selected_alpha"] = metrics["alpha"] == selected_alpha
    metrics["gate"] = metrics["target"].map(ANNOTATION_TARGET_F1_GATES)
    metrics["pass"] = metrics["donor_blocked_F1"] >= metrics["gate"]
    metrics.to_csv(
        args.step3_dir / "DONOR_BLOCKED_CELLTYPIST_STYLE_TARGET_CV.csv",
        index=False,
    )
    alpha_summary.to_csv(
        args.step3_dir / "CELLTYPIST_STYLE_ALPHA_SELECTION.csv", index=False
    )

    selected_metrics = metrics.loc[metrics["selected_alpha"]].copy()
    for target in TARGETS:
        outcome = fine == target
        index = training_indices(
            target,
            fine,
            donors,
            np.ones(len(outcome), dtype=bool),
            f"{target}|alpha-{selected_alpha}|final",
        )
        model = make_model(selected_alpha)
        model.fit(x[index], outcome[index])
        np.savez_compressed(
            args.step3_dir
            / f"FROZEN_CELLTYPIST_STYLE_{target.replace('+', 'plus')}.npz",
            target=np.asarray([target]),
            feature_ids=feature_ids,
            feature_symbols=feature_symbols,
            feature_sd=feature_sd,
            cohort_levels=np.asarray([1, 2, 3, 4]),
            alpha=np.asarray([selected_alpha]),
            threshold=np.asarray([0.5]),
            classes=model.classes_,
            coef=model.coef_,
            intercept=model.intercept_,
        )

    c_m = float(summary["annotation_target_F1"]["cM"])
    target_f1 = {
        row["target"]: float(row["donor_blocked_F1"])
        for _, row in selected_metrics.iterrows()
    }
    target_f1["cM"] = c_m
    annotation_pass = bool(selected_metrics["pass"].all()) and (
        c_m >= ANNOTATION_TARGET_F1_GATES["cM"]
    )
    summary["annotation_target_F1_initial_general_fine"] = summary[
        "annotation_target_F1"
    ]
    summary["annotation_target_F1"] = target_f1
    summary["annotation_selected_methods"] = {
        "cM": "pilot-only donor-balanced broad logistic in Global RMT scores",
        "T4_naive": "pilot-only CellTypist-style sparse linear one-vs-rest",
        "CytoT_GZMH+": "pilot-only CellTypist-style sparse linear one-vs-rest",
    }
    summary["annotation_refinement"] = {
        "protocol_sha256": protocol_sha,
        "selected_alpha": selected_alpha,
        "RMT_objects_changed": False,
        "F1_gates_changed": False,
        "validation_expression_rows_read": 0,
    }
    summary["checks"]["annotation_target_F1_gates"] = annotation_pass
    summary["status"] = "PASS" if annotation_pass else "HOLD"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    original_report = args.step3_dir / "STEP3_REPORT.md"
    if not (args.step3_dir / "INITIAL_STEP3_HOLD_REPORT.md").exists():
        shutil.copy2(
            original_report, args.step3_dir / "INITIAL_STEP3_HOLD_REPORT.md"
        )
    mode_results = pd.DataFrame(summary["mode_results"])
    report = [
        "# SLE disease application: Step 3 pilot-only RMT reference freeze",
        "",
        f"**Decision: {summary['status']}**",
        "",
        "Only the 78 frozen pilot donors were used; validation expression rows read: 0.",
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
        "Full-depth pilot RNA is the loading reference only; Y remains the donor SLE/healthy label. All later designs must use the frozen transform and V_ref.",
        "",
        "Processing cohort is residualized only orthogonally to protected disease, ancestry, sex and age. Donor identity is never projected out.",
        "",
        "## Pilot-only annotation lock",
        "",
        "The general 14-class factor annotator is retained as an audit artifact. Because it did not pass the unchanged naive-CD4 gate, target-specific sparse linear annotators were selected entirely within the same donor-blocked pilot folds, using the already frozen Global genes.",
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
        handle.write("annotation_refinement=pilot_only_celltypist_style_sparse_linear\n")
        handle.write("step3c_validation_raw_rows_read=0\n")
        handle.write("RMT_objects_changed_by_step3c=FALSE\n")
        handle.write("annotation_F1_gates_changed_by_step3c=FALSE\n")
    checksum = args.step3_dir / "CHECKSUMS.sha256"
    files = sorted(
        path
        for path in args.step3_dir.iterdir()
        if path.is_file() and path.name != checksum.name
    )
    with checksum.open("w") as handle:
        for path in files:
            handle.write(f"{sha256_file(path)}  {path.name}\n")
    print(
        json.dumps(
            {
                "status": summary["status"],
                "selected_alpha": selected_alpha,
                "target_F1": target_f1,
                "protocol_sha256": protocol_sha,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
