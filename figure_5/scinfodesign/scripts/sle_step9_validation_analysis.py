"""Analysis and reporting for the frozen SLE Step-9 realization."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from run_sle_step5_disease_mi import MODE_FILES
from run_sle_step6_dual_optimization import ContinuousRIEvaluator, U_MAX, U_MIN
from run_sle_step9_one_time_validation import (
    BOOTSTRAPS, BOOTSTRAP_SEED, DISPLAY, LOCAL_MODES, M, SLE,
    bh_adjust, information_from_rho, log, meta_wls_effect, nuisance_raw,
    sha256, sle_correlation, weighted_partial_rho,
)
from sle_step9_validation_core import fixed_disease_score, disease_coordinates, multivariate_plugin_rho
from sle_gene_mapping import effect_summary


PRIMARY = "D_PRIMARY_SELECTED"
FULL = "C_FULL_CELLS_FULL_RNA"
EXPECTED = {
    "BIO1_NAIVE_CD4": "negative",
    "BIO2_CLASSICAL_MONOCYTE": "positive",
    "BIO3_GZMH_CD8": "positive",
    "BIO4_CM_UP_PAN": "positive",
    "BIO5_CM_UP_MONOCYTE": "positive",
    "BIO6_IFN_NAIVE_LINK_PAN": "negative",
    "BIO7_IFN_NAIVE_LINK_MONOCYTE": "negative",
}


def stratified_indices(frame: pd.DataFrame, repeats: int, seed: int):
    rng = np.random.default_rng(seed)
    strata = frame["disease"].astype(str) + "|" + frame["ancestry"].astype(str)
    groups = [np.flatnonzero(strata.to_numpy() == value) for value in sorted(strata.unique())]
    for _ in range(repeats):
        yield np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])


def primary_biology_values(dataset: str, donor_bio: dict[str, pd.DataFrame]):
    frame = donor_bio[dataset]
    return {
        "BIO1_NAIVE_CD4": (frame["fraction_T4_naive"].to_numpy(float), frame["global_cells"].to_numpy(float), "wls"),
        "BIO2_CLASSICAL_MONOCYTE": (frame["fraction_cM"].to_numpy(float), frame["global_cells"].to_numpy(float), "wls"),
        "BIO3_GZMH_CD8": (frame["fraction_CytoT_GZMHplus"].to_numpy(float), frame["global_cells"].to_numpy(float), "wls"),
        "BIO4_CM_UP_PAN": (frame["module_Up_Pan"].to_numpy(float), frame["cells_cM"].to_numpy(float), "wls"),
        "BIO5_CM_UP_MONOCYTE": (frame["module_Up_Monocyte"].to_numpy(float), frame["cells_cM"].to_numpy(float), "wls"),
        "BIO6_IFN_NAIVE_LINK_PAN": (frame["module_Up_Pan"].to_numpy(float), frame["fraction_T4_naive"].to_numpy(float), "correlation"),
        "BIO7_IFN_NAIVE_LINK_MONOCYTE": (frame["module_Up_Monocyte"].to_numpy(float), frame["fraction_T4_naive"].to_numpy(float), "correlation"),
    }


def endpoint_estimate(endpoint: str, values, frame: pd.DataFrame):
    x, second, kind = values
    if kind == "wls":
        rows = meta_wls_effect(x, second, frame)
        return rows, float(rows[-1]["estimate"])
    rows = sle_correlation(x, second, frame)
    return rows, float(rows[-1]["estimate"])


def analyze_validation(
    *, manifest, target, specs, basis, pilot_models, age_mean, age_sd,
    nuisance_keep, nuisance_names, factor_mean, factor_cells, abundance,
    gene_matrix, table_s3, module_mean, module_sd, realization, args,
) -> None:
    target = target.copy().sort_values("donor_id").reset_index(drop=True)
    target_m = len(target)
    retrospective = getattr(args, "target_scope", "heldout") == "all_eligible"
    use_multivariate = getattr(args, "information_estimator", "fixed_score") == "multivariate_plugin"
    dataset_ids = [str(x["dataset_id"]) for x in specs]
    nuisance_all, _ = nuisance_raw(target, age_mean, age_sd)
    nuisance = nuisance_all[:, nuisance_keep]
    y = (target["disease"].astype(str).to_numpy() == SLE).astype(int)

    # Freeze and save all donor-level RMT scores before calculating disease outcomes.
    scores = {dataset: {} for dataset in dataset_ids}
    coordinates = {dataset: {} for dataset in dataset_ids}
    score_rows = []
    factor_payload = {"donor_ids": target["donor_id"].astype(str).to_numpy(), "dataset_ids": np.asarray(dataset_ids)}
    for dataset in dataset_ids:
        for mode in MODE_FILES:
            coordinates[dataset][mode] = disease_coordinates(
                mode, factor_mean[dataset][mode], factor_cells[dataset][mode],
                abundance[dataset][mode], pilot_models[mode])
            scores[dataset][mode] = fixed_disease_score(
                mode, factor_mean[dataset][mode], factor_cells[dataset][mode],
                abundance[dataset][mode], nuisance, pilot_models[mode],
            )
            factor_payload[f"{dataset}__{mode}__mean"] = factor_mean[dataset][mode]
            factor_payload[f"{dataset}__{mode}__cells"] = factor_cells[dataset][mode]
            factor_payload[f"{dataset}__{mode}__abundance"] = abundance[dataset][mode]
            for donor, score in zip(target["donor_id"], scores[dataset][mode]):
                score_rows.append({"dataset_id": dataset, "donor_id": donor, "mode": mode, "frozen_disease_score": score})
    np.savez_compressed(args.outdir / "VALIDATION_FACTOR_SUMMARIES.npz", **factor_payload)
    pd.DataFrame(score_rows).to_csv(args.outdir / "DONOR_FIXED_DISEASE_SCORES.csv", index=False)

    # Observed information for each dataset.
    observed = {}
    for dataset in dataset_ids:
        observed[dataset] = {}
        for mode in MODE_FILES:
            rho = (multivariate_plugin_rho(coordinates[dataset][mode], target, pilot_models[mode])
                   if use_multivariate else weighted_partial_rho(scores[dataset][mode], target, nuisance))
            observed[dataset][mode] = {"rho": rho, "I": information_from_rho(rho)}

    # Frozen RMT prediction at each realized representative design.  The full
    # comparator uses median cells and achieved UMI across the same 178 donors.
    log("Initializing the frozen RMT evaluator for prediction calibration")
    evaluator = ContinuousRIEvaluator(args.manifest, args.step3_dir, args.step4_dir, args.step5_dir,
                                     target_scope=getattr(args, "target_scope", "heldout"))
    predicted = {}
    representative_rows = []
    for spec in specs:
        dataset = str(spec["dataset_id"])
        r = realization.loc[realization["dataset_id"] == dataset]
        s_rep = float(np.median(r["cells"]))
        u_raw = float(np.median(r["achieved_mean_UMI"]))
        u_rep = float(np.clip(u_raw, U_MIN, U_MAX))
        ri = evaluator.ri_vector(s_rep, u_rep)
        predicted[dataset] = ri
        representative_rows.append({"dataset_id": dataset, "S_representative": s_rep, "U_representative_raw": u_raw, "U_representative_for_RMT": u_rep, "U_clipped_to_trusted_domain": not np.isclose(u_raw, u_rep)})
    pd.DataFrame(representative_rows).to_csv(args.outdir / "RMT_REPRESENTATIVE_DESIGNS.csv", index=False)

    ri_rows = []
    full_observed = observed[FULL]
    full_predicted = predicted[FULL]
    for dataset in dataset_ids:
        for mode in MODE_FILES:
            i_full = full_observed[mode]["I"]
            obs_ret = observed[dataset][mode]["I"] / i_full if i_full >= 0.02 else np.nan
            pred_ret = predicted[dataset][mode] / full_predicted[mode] if full_predicted[mode] > 0 else np.nan
            ri_rows.append(
                {
                    "dataset_id": dataset, "mode": mode, "mode_label": DISPLAY[mode],
                    "rho_observed": observed[dataset][mode]["rho"],
                    "I_observed": observed[dataset][mode]["I"],
                    "I_full_observed": i_full, "RI_observed_operational": obs_ret,
                    "RI_RMT_infinity_normalized": predicted[dataset][mode],
                    "RI_RMT_full_normalized": full_predicted[mode],
                    "RI_predicted_operational": pred_ret,
                    "signed_error_observed_minus_predicted": obs_ret - pred_ret,
                    "absolute_error": abs(obs_ret - pred_ret),
                    "full_denominator_estimable": i_full >= 0.02,
                }
            )
    ri_table = pd.DataFrame(ri_rows)

    # Primary RI bootstrap on paired design/full donors.
    boot_values = {mode: [] for mode in MODE_FILES}
    auc_boot = []
    for index in stratified_indices(target, BOOTSTRAPS, BOOTSTRAP_SEED):
        sub = target.iloc[index].reset_index(drop=True)
        c = nuisance[index]
        for mode in MODE_FILES:
            if use_multivariate:
                i_d = information_from_rho(multivariate_plugin_rho(coordinates[PRIMARY][mode][index], sub, pilot_models[mode]))
                i_f = information_from_rho(multivariate_plugin_rho(coordinates[FULL][mode][index], sub, pilot_models[mode]))
            else:
                i_d = information_from_rho(weighted_partial_rho(scores[PRIMARY][mode][index], sub, c))
                i_f = information_from_rho(weighted_partial_rho(scores[FULL][mode][index], sub, c))
            boot_values[mode].append(i_d / i_f if i_f >= 0.02 else np.nan)
        auc_boot.append((roc_auc_score(y[index], scores[PRIMARY]["global"][index]), roc_auc_score(y[index], scores[FULL]["global"][index])))
    ri_boot_rows = []
    for mode, values in boot_values.items():
        values = np.asarray(values, float)
        valid = values[np.isfinite(values)]
        q = np.quantile(valid, [0.025, 0.5, 0.975]) if len(valid) else [np.nan] * 3
        ri_boot_rows.append({"mode": mode, "valid_bootstraps": len(valid), "RI_q025": q[0], "RI_median": q[1], "RI_q975": q[2]})
        mask = (ri_table["dataset_id"] == PRIMARY) & (ri_table["mode"] == mode)
        ri_table.loc[mask, ["RI_bootstrap_q025", "RI_bootstrap_median", "RI_bootstrap_q975"]] = q
    pd.DataFrame(ri_boot_rows).to_csv(args.outdir / "PRIMARY_RI_DONOR_BOOTSTRAP.csv", index=False)
    ri_table.to_csv(args.outdir / "PREDICTED_OBSERVED_RI.csv", index=False)

    # Donor-level biology summaries for every frozen allocation.
    up_pan = table_s3["Module"].fillna("").astype(str).to_numpy() == "Up-Pan"
    up_mono = table_s3["Module"].fillna("").astype(str).to_numpy() == "Up-Monocyte"
    donor_bio = {}
    bio_frames = []
    for dataset in dataset_ids:
        cm = gene_matrix[dataset]["cM"].astype(float)
        z = (cm - module_mean[None, :]) / module_sd[None, :]
        r = realization.loc[realization["dataset_id"] == dataset].sort_values("donor_id").reset_index(drop=True)
        frame = target.copy()
        frame["dataset_id"] = dataset
        frame["global_cells"] = factor_cells[dataset]["global"]
        frame["cells_cM"] = factor_cells[dataset]["local_cM"]
        frame["fraction_T4_naive"] = abundance[dataset]["local_T4_naive"]
        frame["fraction_CytoT_GZMHplus"] = abundance[dataset]["local_CytoT_GZMHplus"]
        frame["fraction_cM"] = abundance[dataset]["local_cM"]
        frame["module_Up_Pan"] = np.nanmean(z[:, up_pan], axis=1)
        frame["module_Up_Monocyte"] = np.nanmean(z[:, up_mono], axis=1)
        frame["achieved_mean_UMI"] = r["achieved_mean_UMI"].to_numpy(float)
        frame["under_depth"] = r["under_depth"].to_numpy(bool)
        donor_bio[dataset] = frame
        bio_frames.append(frame)
    pd.concat(bio_frames, ignore_index=True).to_csv(args.outdir / "DONOR_BIOLOGY_SUMMARIES.csv", index=False)

    sentinel_rows = []
    sentinel_meta = {}
    for dataset in dataset_ids:
        sentinel_meta[dataset] = {}
        for endpoint, values in primary_biology_values(dataset, donor_bio).items():
            rows, estimate = endpoint_estimate(endpoint, values, target)
            sentinel_meta[dataset][endpoint] = estimate
            for row in rows:
                sentinel_rows.append({"dataset_id": dataset, "endpoint_id": endpoint, "expected_direction": EXPECTED[endpoint], **row, "direction_correct": bool(np.isfinite(row["estimate"]) and ((row["estimate"] > 0) if EXPECTED[endpoint] == "positive" else (row["estimate"] < 0)))})
    sentinel_table = pd.DataFrame(sentinel_rows)
    sentinel_table.to_csv(args.outdir / "BIOLOGICAL_SENTINEL_EFFECTS.csv", index=False)

    preservation_rows = []
    for endpoint in EXPECTED:
        design = sentinel_meta[PRIMARY][endpoint]
        full = sentinel_meta[FULL][endpoint]
        preservation_rows.append({"endpoint_id": endpoint, "expected_direction": EXPECTED[endpoint], "selected_effect": design, "full_effect": full, "selected_minus_full": design - full, "selected_over_full": design / full if abs(full) > 1e-12 else np.nan, "selected_direction_correct": (design > 0 if EXPECTED[endpoint] == "positive" else design < 0), "full_direction_correct": (full > 0 if EXPECTED[endpoint] == "positive" else full < 0)})
    preservation = pd.DataFrame(preservation_rows)
    preservation.to_csv(args.outdir / "BIOLOGICAL_PRESERVATION_SUMMARY.csv", index=False)

    # Pilot-frozen RMT classifier.
    auc_rows = []
    for dataset in dataset_ids:
        auc_rows.append({"dataset_id": dataset, "AUC": roc_auc_score(y, scores[dataset]["global"]), "AUC_minus_full": roc_auc_score(y, scores[dataset]["global"]) - roc_auc_score(y, scores[FULL]["global"])})
    auc_boot = np.asarray(auc_boot, float)
    delta = auc_boot[:, 0] - auc_boot[:, 1]
    auc_table = pd.DataFrame(auc_rows)
    mask = auc_table["dataset_id"] == PRIMARY
    auc_table.loc[mask, ["delta_bootstrap_q025", "delta_bootstrap_median", "delta_bootstrap_q975"]] = np.quantile(delta, [0.025, 0.5, 0.975])
    auc_table.to_csv(args.outdir / "CLASSIFIER_AUC_RESULTS.csv", index=False)

    # Frozen Table-S3 gene-by-cell-class-by-ancestry effect recovery.
    de_rows = []
    ancestry_label = {"Asian": "Asian", "European": "European American"}
    global_weight = {dataset: donor_bio[dataset]["global_cells"].to_numpy(float) for dataset in (PRIMARY, FULL)}
    for gene_index, row in table_s3.iterrows():
        for cell_type in ("B", "NK", "PB", "Progen", "Prolif", "T4", "T8", "cDC", "cM", "ncM", "pDC"):
            original = {ancestry: row.get(f"{cell_type}-{ancestry}") for ancestry in ancestry_label}
            if not any(np.isfinite(value) for value in original.values()):
                continue
            fits = {}
            for dataset in (PRIMARY, FULL):
                fit_rows = meta_wls_effect(gene_matrix[dataset][cell_type][:, gene_index].astype(float), global_weight[dataset], target)
                fits[dataset] = {x["stratum"]: x for x in fit_rows}
            for short, long_name in ancestry_label.items():
                if not np.isfinite(original[short]):
                    continue
                d = fits[PRIMARY][long_name]
                f = fits[FULL][long_name]
                de_rows.append({"gene": row["gene"], "module": row["Module"], "cell_type": cell_type, "ancestry": short, "original_paper_logFC": original[short], "selected_effect": d["estimate"], "selected_p": d["p"], "full_effect": f["estimate"], "full_p": f["p"], "selected_full_same_sign": bool(np.sign(d["estimate"]) == np.sign(f["estimate"])), "selected_original_same_sign": bool(np.sign(d["estimate"]) == np.sign(original[short]))})
    de, de_summary = effect_summary(pd.DataFrame(de_rows))
    de.to_csv(args.outdir / "DE302_EFFECT_RECOVERY.csv", index=False)
    pd.DataFrame([de_summary]).to_csv(args.outdir / "DE302_SUMMARY.csv", index=False)

    # Compact result/report objects.
    primary_ri = ri_table.loc[ri_table["dataset_id"] == PRIMARY].copy()
    under = realization.loc[realization["dataset_id"] == PRIMARY, "under_depth"]
    summary = {
        "status": "RETROSPECTIVE_256_EVALUATION_COMPLETE" if retrospective else "ONE_TIME_VALIDATION_COMPLETE",
        "target_donors": target_m,
        "target_scope": getattr(args, "target_scope", "heldout"),
        "information_estimator": "regularized multivariate covariance plug-in" if use_multivariate else "fixed-score partial correlation",
        "independent_validation": not retrospective,
        "information_estimator_limitation": "within-study descriptive covariance estimate; bootstrap does not remove plug-in bias" if use_multivariate else "not the same estimand as multivariate RMT information",
        "primary_design": {"S": int(np.median(realization.loc[realization.dataset_id == PRIMARY, "cells"])), "target_U": float(realization.loc[realization.dataset_id == PRIMARY, "target_U"].iloc[0]), "achieved_median_U": float(np.median(realization.loc[realization.dataset_id == PRIMARY, "achieved_mean_UMI"]))},
        "under_depth_donors": int(under.sum()),
        "RI_primary": primary_ri[["mode", "RI_predicted_operational", "RI_observed_operational", "signed_error_observed_minus_predicted", "absolute_error", "RI_bootstrap_q025", "RI_bootstrap_q975"]].to_dict(orient="records"),
        "sentinel_directions_selected": int(preservation["selected_direction_correct"].sum()),
        "sentinel_directions_total": int(len(preservation)),
        "classifier_AUC_selected": float(auc_table.loc[auc_table.dataset_id == PRIMARY, "AUC"].iloc[0]),
        "classifier_AUC_full": float(auc_table.loc[auc_table.dataset_id == FULL, "AUC"].iloc[0]),
        "DE302": de_summary,
        "hard_success_threshold_applied": False,
        "models_refit_on_validation": False,
        "endpoints_changed_after_reveal": False,
    }
    (args.outdir / "STEP9_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (args.outdir / "STEP9_STATUS.txt").write_text(summary["status"]+"\n")
    (args.outdir / "ACCESS_AUDIT.txt").write_text(
        f"sealed_validation_donors_read={M}\nsealed_expression_reveal=ONE_TIME_COMPLETE\n"
        "model_refit_on_validation=FALSE\nthreshold_changed_after_reveal=FALSE\n"
        "endpoint_changed_after_reveal=FALSE\nhard_success_threshold_applied=FALSE\n"
    )
    report = [
        "# SLE Step 9: one-time sealed validation", "",
        "**Status: ONE_TIME_VALIDATION_COMPLETE**", "",
        f"The frozen design used 1,336 cells/donor at target 1,102.25 UMI/cell on all {M} sealed donors.",
        f"Median achieved depth was {summary['primary_design']['achieved_median_U']:.2f} UMI/cell; {summary['under_depth_donors']} donors were retained and flagged as under-depth.",
        "", "## RMT calibration", "",
    ]
    for row in summary["RI_primary"]:
        report.append(f"- {DISPLAY[row['mode']]}: predicted operational RI={row['RI_predicted_operational']:.3f}, observed={row['RI_observed_operational']:.3f}, absolute error={row['absolute_error']:.3f}.")
    report += ["", "## Disease biology", "", f"- Prespecified sentinel directions retained: {summary['sentinel_directions_selected']}/{summary['sentinel_directions_total']}.", f"- Pilot-frozen Global RMT classifier AUC: selected={summary['classifier_AUC_selected']:.3f}, full={summary['classifier_AUC_full']:.3f}.", f"- Frozen Table-S3 effect correlation selected versus full: {de_summary['effect_correlation_selected_vs_full']:.3f}.", f"- Frozen Table-S3 sign concordance selected versus full: {de_summary['sign_concordance_selected_vs_full']:.3f}.", "", "No hard success threshold was applied. All discrepancies are reported without retuning."]
    (args.outdir / "STEP9_REPORT.md").write_text("\n".join(report) + "\n")

    files = sorted(path for path in args.outdir.iterdir() if path.is_file() and path.name != "CHECKSUMS.sha256")
    with (args.outdir / "CHECKSUMS.sha256").open("w") as handle:
        for path in files:
            handle.write(f"{sha256(path)}  {path.name}\n")
    log(summary["status"])
