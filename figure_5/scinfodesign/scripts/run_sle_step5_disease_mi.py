#!/usr/bin/env python3
"""Step 5: pilot-only donor-aware disease MI for the SLE application.

The statistical unit is the donor. Full-depth pilot RNA is projected into
the frozen Step-3 bases, then combined with the Step-4 q(U) laws. Labels are
also used by the protected batch reference; nested CV must rebuild that step.
Non-pilot expression,
optimization, p-value gates, and hidden biological endpoints remain forbidden.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.linalg as la
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

from run_sle_step4_q_depth_law import predict_model, stable_hash
from sle_pilot_crossfit import CachedRepresentation, nested_crossfit, select_target


SEED = 20260821
SLE = "systemic lupus erythematosus"
CONTROL = "normal"
SCALE_FACTOR = 10000.0
FOLDS = 5
RIDGE_GRID = np.asarray([1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0])
MIN_LOCAL_CELLS_FOR_SCORE = 5
TARGET_LOCAL_COVERAGE_CELLS = 5
COUNT_BOOTSTRAPS = 500
DISEASE_BOOTSTRAPS = 1000
S_SURFACE = np.asarray([100, 150, 200, 300, 450, 600, 800, 1000, 1500, 2000, 3000, 5000])
U_SURFACE = np.asarray([250, 350, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2657.864501424501])
EXPECTED_STEP2_SHA = "e2f8c4c8b6680a8858d485ffa76e06a0f1556e8c2a646d56d156f62042eefc58"
EXPECTED_STEP4_STATUS = "PASS_Q_DEPTH_MODEL"

MODE_FILES = {
    "global": "FROZEN_GLOBAL_RMT_BASIS.npz",
    "local_T4_naive": "FROZEN_LOCAL_T4_NAIVE_RMT_BASIS.npz",
    "local_CytoT_GZMHplus": "FROZEN_LOCAL_CYTOT_GZMHPLUS_RMT_BASIS.npz",
    "local_cM": "FROZEN_LOCAL_CM_RMT_BASIS.npz",
}
MODE_LABELS = {
    "global": (None, None),
    "local_T4_naive": ("ct_cov", "T4_naive"),
    "local_CytoT_GZMHplus": ("ct_cov", "CytoT_GZMH+"),
    "local_cM": ("author_cell_type", "cM"),
}


def log(message: str) -> None:
    print(message, flush=True)


def sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def log_normalize(counts: sp.csr_matrix, library: np.ndarray) -> sp.csr_matrix:
    result = counts.astype(np.float32, copy=True)
    result = result.multiply((SCALE_FACTOR / library)[:, None]).tocsr()
    np.log1p(result.data, out=result.data)
    result.eliminate_zeros()
    return result


def project_scores(
    counts: sp.csr_matrix,
    library: np.ndarray,
    mean: np.ndarray,
    sd: np.ndarray,
    loadings: np.ndarray,
) -> np.ndarray:
    normalized = log_normalize(counts, library)
    weighted = loadings / sd[:, None]
    offset = (mean / sd) @ loadings
    return np.asarray(normalized @ weighted, dtype=np.float64) - offset[None, :]


def make_folds(manifest: pd.DataFrame) -> dict[str, int]:
    assignment: dict[str, int] = {}
    for _, frame in manifest.groupby(["disease", "ancestry"], observed=True):
        donors = sorted(
            frame["donor_id"].astype(str),
            key=lambda donor: (stable_hash(f"step5-fold|{donor}"), donor),
        )
        for position, donor in enumerate(donors):
            assignment[donor] = position % FOLDS
    return assignment


def nuisance_matrix(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    age = frame["age"].to_numpy(float)
    age = (age - np.mean(age)) / max(float(np.std(age)), 1e-12)
    columns = [
        np.ones(len(frame)),
        (frame["ancestry"].astype(str).to_numpy() == "Asian").astype(float),
        (frame["sex"].astype(str).to_numpy() == "male").astype(float),
        age,
        frame["cohort_fraction_1"].to_numpy(float),
        frame["cohort_fraction_2"].to_numpy(float),
        frame["cohort_fraction_3"].to_numpy(float),
    ]
    names = ["intercept", "Asian", "male", "age_z", "cohort_fraction_1", "cohort_fraction_2", "cohort_fraction_3"]
    matrix = np.column_stack(columns)
    independent = []
    current = np.empty((len(frame), 0))
    for j in range(matrix.shape[1]):
        trial = np.column_stack([current, matrix[:, j]])
        if np.linalg.matrix_rank(trial) > np.linalg.matrix_rank(current):
            independent.append(j)
            current = trial
    return matrix[:, independent], [names[j] for j in independent]


def weighted_residualize(
    h: np.ndarray, y: np.ndarray, frame: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    disease = frame["disease"].astype(str).to_numpy()
    n_case = int(np.sum(disease == SLE))
    n_control = int(np.sum(disease == CONTROL))
    weights = np.where(disease == SLE, 0.5 / n_case, 0.5 / n_control)
    weights *= len(frame) / weights.sum()
    root = np.sqrt(weights)
    c, names = nuisance_matrix(frame)
    cw = root[:, None] * c
    hw = root[:, None] * h
    yw = root * y
    q, _ = np.linalg.qr(cw, mode="reduced")
    hr = hw - q @ (q.T @ hw)
    yr = yw - q @ (q.T @ yw)
    scale_h = np.sqrt(np.sum(hr * hr, axis=0))
    if np.any(scale_h <= 1e-12) or np.linalg.norm(yr) <= 1e-12:
        raise RuntimeError("degenerate residualized disease design")
    return hr / scale_h, yr / np.linalg.norm(yr), scale_h, names


def ridge_fit(x: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    return la.solve(
        x.T @ x + ridge * np.eye(x.shape[1]),
        x.T @ y,
        assume_a="pos",
        check_finite=False,
    )


def positive_rho(y: np.ndarray, prediction: np.ndarray) -> float:
    if np.std(prediction) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0
    correlation = float(np.corrcoef(y, prediction)[0, 1])
    return max(correlation, 0.0) ** 2


def select_ridge_inner(x: np.ndarray, y: np.ndarray, folds: np.ndarray) -> float:
    scores = []
    for ridge in RIDGE_GRID:
        prediction = np.full(len(y), np.nan)
        for fold in sorted(set(folds)):
            test = folds == fold
            train = ~test
            if train.sum() <= x.shape[1] // 4 or test.sum() < 2:
                continue
            prediction[test] = x[test] @ ridge_fit(x[train], y[train], float(ridge))
        valid = np.isfinite(prediction)
        scores.append((positive_rho(y[valid], prediction[valid]), float(ridge)))
    return sorted(scores, key=lambda item: (-item[0], -item[1]))[0][1]


def crossfit_disease(
    x: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
) -> dict[str, object]:
    prediction = np.full(len(y), np.nan)
    outer_ridges = []
    for fold in range(FOLDS):
        test = folds == fold
        train = ~test
        inner_ridge = select_ridge_inner(x[train], y[train], folds[train])
        outer_ridges.append(inner_ridge)
        prediction[test] = x[test] @ ridge_fit(x[train], y[train], inner_ridge)
    if np.any(~np.isfinite(prediction)):
        raise RuntimeError("incomplete donor-blocked disease predictions")
    rho_cv = positive_rho(y, prediction)
    auc = float(roc_auc_score(labels, prediction))
    final_ridge = select_ridge_inner(x, y, folds)
    return {
        "prediction": prediction,
        "rho_cv": rho_cv,
        "auc": auc,
        "final_ridge": final_ridge,
        "outer_ridges": outer_ridges,
    }


def bootstrap_rho(
    y: np.ndarray,
    prediction: np.ndarray,
    frame: pd.DataFrame,
    repeats: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    strata = frame["disease"].astype(str) + "|" + frame["ancestry"].astype(str)
    groups = [np.flatnonzero(strata.to_numpy() == value) for value in sorted(strata.unique())]
    result = []
    for _ in range(repeats):
        index = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        result.append(positive_rho(y[index], prediction[index]))
    return np.asarray(result)


def disease_contract(
    h: np.ndarray,
    y_binary: np.ndarray,
    frame: pd.DataFrame,
    folds: np.ndarray,
    representation_provider,
) -> dict[str, object]:
    h_standard, y_standard, h_scale, nuisance_names = weighted_residualize(
        h, y_binary.astype(float), frame
    )
    # All-pilot residualization above is for the final fitted contract only.
    # Out-of-fold calibration uses independent training-fold representations.
    crossfit = nested_crossfit(representation_provider, y_binary, frame, folds)
    covariance = h_standard.T @ h_standard
    crosscovariance = h_standard.T @ y_standard
    ridge = float(crossfit["final_ridge"])
    inverse = la.inv(covariance + ridge * np.eye(h.shape[1]), check_finite=False)
    rho_raw = float(crosscovariance @ inverse @ crosscovariance)
    rho_cv = float(crossfit["rho_cv"])
    shrink = min(1.0, math.sqrt(max(rho_cv, 0.0) / max(rho_raw, 1e-15)))
    g = crosscovariance * shrink
    rho_infinity = float(g @ inverse @ g)
    rho_infinity = min(max(rho_infinity, 0.0), 1.0 - 1e-10)
    i_infinity = -0.5 * math.log1p(-rho_infinity)
    bootstrap = bootstrap_rho(
        np.asarray(crossfit["target"]), np.asarray(crossfit["prediction"]), frame,
        DISEASE_BOOTSTRAPS, SEED + h.shape[1],
    )
    return {
        "H_standard": h_standard,
        "y_standard": y_standard,
        "H_scale": h_scale,
        "nuisance_names": nuisance_names,
        "G": covariance,
        "g_raw": crosscovariance,
        "g_shrunk": g,
        "ridge": ridge,
        "rho_raw": rho_raw,
        "rho_cv": rho_cv,
        "rho_infinity": rho_infinity,
        "I_infinity": i_infinity,
        "shrinkage": shrink,
        "oof_prediction": np.asarray(crossfit["prediction"]),
        "oof_auc": float(crossfit["auc"]),
        "outer_ridges": np.asarray(crossfit["outer_ridges"]),
        "fold_audit": crossfit["fold_audit"],
        "bootstrap_rho": bootstrap,
    }


def attenuated_rho(contract: dict[str, object], recovery: np.ndarray) -> float:
    recovery = np.clip(np.asarray(recovery, dtype=float), 0.0, 1.0)
    root = np.sqrt(recovery)
    g = np.asarray(contract["g_shrunk"])
    covariance = np.asarray(contract["G"])
    ridge = float(contract["ridge"])
    observed_covariance = (
        root[:, None] * covariance * root[None, :]
        + np.diag(1.0 - recovery)
        + ridge * np.eye(len(recovery))
    )
    observed_crosscovariance = root * g
    rho = float(
        observed_crosscovariance
        @ la.solve(observed_covariance, observed_crosscovariance, assume_a="pos", check_finite=False)
    )
    return min(max(rho, 0.0), float(contract["rho_infinity"]))


def rmt_recovery(q: np.ndarray, c: float) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    result = np.zeros_like(q)
    active = q > math.sqrt(c)
    result[active] = (q[active] ** 2 - c) / (q[active] * (q[active] + 1.0))
    return np.clip(result, 0.0, 1.0)


def variance_components(
    means: np.ndarray,
    within: np.ndarray,
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    noise = within / np.maximum(counts[:, None], 1)
    between = np.maximum(np.var(means, axis=0, ddof=1) - np.mean(noise, axis=0), 1e-8)
    within_typical = np.nanmedian(within, axis=0)
    reliability = between[None, :] / (between[None, :] + noise)
    center = np.mean(means, axis=0)
    shrunken = center[None, :] + reliability * (means - center[None, :])
    return shrunken, between, within_typical


def local_count_support(
    mode: str,
    s: int,
    pilot_frame: pd.DataFrame,
    target_frame: pd.DataFrame,
    within_by_donor: np.ndarray,
    between: np.ndarray,
    seed: int,
) -> dict[str, np.ndarray | float]:
    rng = np.random.default_rng(seed)
    pilot_stratum = pilot_frame["disease"].astype(str) + "|" + pilot_frame["ancestry"].astype(str)
    target_stratum = target_frame["disease"].astype(str) + "|" + target_frame["ancestry"].astype(str)
    pilot_fraction = pilot_frame[f"fraction_{mode}"].to_numpy(float)
    stratum_index = {
        value: np.flatnonzero(pilot_stratum.to_numpy() == value)
        for value in sorted(pilot_stratum.unique())
    }
    total_cells = []
    coverage = []
    mean_noise = []
    for _ in range(COUNT_BOOTSTRAPS):
        chosen = []
        for value in target_stratum:
            candidates = stratum_index.get(value)
            if candidates is None or not len(candidates):
                disease = value.split("|", 1)[0]
                candidates = np.flatnonzero(pilot_frame["disease"].astype(str).to_numpy() == disease)
            chosen.append(int(rng.choice(candidates)))
        chosen = np.asarray(chosen, dtype=int)
        n = rng.binomial(s, np.clip(pilot_fraction[chosen], 0, 1))
        covered = n >= TARGET_LOCAL_COVERAGE_CELLS
        total_cells.append(int(n.sum()))
        coverage.append(float(np.mean(covered)))
        if np.any(covered):
            mean_noise.append(np.mean(within_by_donor[chosen][covered] / n[covered, None], axis=0))
        else:
            mean_noise.append(np.full(within_by_donor.shape[1], np.inf))
    total_cells = np.asarray(total_cells, dtype=float)
    coverage = np.asarray(coverage, dtype=float)
    mean_noise = np.asarray(mean_noise, dtype=float)
    return {
        "N_q10": float(np.quantile(total_cells, 0.10)),
        "N_median": float(np.median(total_cells)),
        "N_q90": float(np.quantile(total_cells, 0.90)),
        "coverage_q10": float(np.quantile(coverage, 0.10)),
        "coverage_median": float(np.median(coverage)),
        "coverage_q90": float(np.quantile(coverage, 0.90)),
        "noise_q90": np.quantile(mean_noise, 0.90, axis=0),
        "noise_median": np.median(mean_noise, axis=0),
        "noise_q10": np.quantile(mean_noise, 0.10, axis=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--step3-dir", required=True, type=Path)
    parser.add_argument("--step4-dir", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--crossfit-cache-dir", required=True, type=Path)
    parser.add_argument("--target-scope", choices=["heldout", "all_eligible"], default="heldout")
    args = parser.parse_args()
    if args.outdir.exists() and any(args.outdir.iterdir()):
        raise RuntimeError("immutable Step 5 output directory is not empty")
    args.outdir.mkdir(parents=True, exist_ok=True)
    if sha256(args.manifest) != EXPECTED_STEP2_SHA:
        raise RuntimeError("Step-2 donor manifest checksum mismatch")
    if (args.step4_dir / "STEP4_STATUS.txt").read_text().strip() != EXPECTED_STEP4_STATUS:
        raise RuntimeError("Step 4 is not frozen in PASS state")
    if (args.crossfit_cache_dir / "STATUS.txt").read_text().strip() != "PASS_NESTED_PILOT_REPRESENTATIONS":
        raise RuntimeError("training-fold RMT references are incomplete")
    reference_summary = json.loads((args.step3_dir / "STEP3_SUMMARY.json").read_text())
    if reference_summary.get("normalization") != "all_gene_UMI":
        raise RuntimeError("rebuild the full pilot reference with consistent normalization first")
    depth_lock = json.loads((args.step4_dir / "STEP4_PROTOCOL_LOCK.json").read_text())
    if depth_lock.get("step3_summary_sha256") != sha256(args.step3_dir / "STEP3_SUMMARY.json"):
        raise RuntimeError("depth law was not rebuilt from the supplied corrected reference")
    cache_lock = json.loads((args.crossfit_cache_dir / "CACHE_LOCK.json").read_text())
    if cache_lock.get("manifest_sha256") != sha256(args.manifest):
        raise RuntimeError("crossfit cache uses a different donor manifest")

    manifest = pd.read_csv(args.manifest)
    manifest["donor_id"] = manifest["donor_id"].astype(str)
    pilot = manifest.loc[manifest["role"] == "pilot"].copy().sort_values("donor_id").reset_index(drop=True)
    target = select_target(manifest, args.target_scope)
    if len(pilot) != 78:
        raise RuntimeError("pilot/target metadata contract failed")
    fold_map = make_folds(pilot)
    pilot["fold"] = [fold_map[x] for x in pilot["donor_id"]]

    q_parameters = pd.read_csv(args.step4_dir / "Q_MODEL_PARAMETERS.csv")
    q_parameters = q_parameters.loc[q_parameters["downstream_eligible"].astype(bool)].copy()
    if set(q_parameters["mode"]) != set(MODE_FILES):
        raise RuntimeError("Step-4 eligible factor contract failed")

    protocol = {
        "version": "SLE_STEP5_DISEASE_MI_V2_NESTED_REFERENCE",
        "target_scope": args.target_scope,
        "normalization": "all_gene_UMI",
        "crossfit_cache_lock_sha256": sha256(args.crossfit_cache_dir / "CACHE_LOCK.json"),
        "seed": SEED,
        "pilot_expression_scope": "78 pilot donors, all primary-state full-depth cells",
        "target_expression_rows_permitted": 0,
        "target_metadata_donors": len(target),
        "X": "donor-level frozen RNA RMT factor summaries; local blocks prepend cell-class abundance",
        "Y": "donor SLE/healthy label",
        "nuisance": ["ancestry", "sex", "age", "processing-cohort fractions"],
        "donor_projected_out": False,
        "local_classes": ["T4_naive", "CytoT_GZMH+", "cM"],
        "local_aggregation": "each class separate; never average Local MI",
        "disease_alignment": "nested donor-blocked ridge cross-fitting with cross-fitted ceiling shrinkage",
        "finite_design": "RMT loading recovery times donor-mean reliability; local abundance uses binomial reliability",
        "RI_denominator": "batch-adjusted nuisance-partial disease information under perfect recovery of the same pilot-frozen directions",
        "optimization_run": False,
        "significance_gate_used": False,
        "hidden_biological_endpoints_opened": False,
    }
    (args.outdir / "STEP5_PROTOCOL_LOCK.json").write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")

    log("Opening pilot metadata and constructing the expression firewall")
    adata = ad.read_h5ad(args.h5ad, backed="r")
    obs_columns = [
        "donor_id", "disease_state", "ct_cov", "author_cell_type",
    ]
    obs = adata.obs[obs_columns].copy()
    obs["donor_id"] = obs["donor_id"].astype(str)
    obs["raw_row"] = np.arange(len(obs), dtype=np.int64)
    primary_state = dict(zip(pilot["donor_id"], pilot["primary_state"].astype(str)))
    pilot_obs = obs.loc[obs["donor_id"].isin(set(pilot["donor_id"]))].copy()
    pilot_obs = pilot_obs.loc[
        pilot_obs.apply(lambda row: str(row["disease_state"]) == primary_state[row["donor_id"]], axis=1)
    ].copy()
    if set(pilot_obs["donor_id"]) != set(pilot["donor_id"]):
        raise RuntimeError("pilot expression firewall failed")

    raw_names = np.asarray(adata.raw.var_names.astype(str))
    raw_lookup = {name: index for index, name in enumerate(raw_names)}
    basis = {}
    for mode, filename in MODE_FILES.items():
        payload = np.load(args.step3_dir / filename, allow_pickle=True)
        eligible_ids = q_parameters.loc[q_parameters["mode"] == mode, "factor_id"].astype(str).to_numpy()
        all_ids = payload["factor_ids"].astype(str)
        positions = np.asarray([int(np.flatnonzero(all_ids == factor)[0]) for factor in eligible_ids])
        basis[mode] = {
            "features": payload["features"].astype(str),
            "feature_index": np.asarray([raw_lookup[str(x)] for x in payload["features"]], dtype=np.int64),
            "mean": payload["mean"].astype(float),
            "sd": payload["sd"].astype(float),
            "loadings": payload["loadings"][:, positions].astype(float),
            "factor_ids": eligible_ids,
            "p": len(payload["features"]),
            "batch_rank": int(payload["batch_rank"][0]),
        }

    donor_rows = []
    factor_rows = []
    mode_means: dict[str, list[np.ndarray]] = {mode: [] for mode in MODE_FILES}
    mode_within: dict[str, list[np.ndarray]] = {mode: [] for mode in MODE_FILES}
    mode_counts: dict[str, list[int]] = {mode: [] for mode in MODE_FILES}
    log("Projecting all full-depth pilot cells into frozen Global/Local bases")
    for donor_number, donor in enumerate(pilot["donor_id"].astype(str), start=1):
        donor_obs = pilot_obs.loc[pilot_obs["donor_id"] == donor]
        rows = donor_obs["raw_row"].to_numpy(np.int64)
        raw = adata.raw.X[rows, :].tocsr()
        library = np.asarray(raw.sum(axis=1)).ravel().astype(float)
        if np.any(library <= 0):
            raise RuntimeError(f"zero-library pilot cell in donor {donor}")
        donor_result = {"donor_id": donor, "global_cells": len(rows)}
        for mode, (column, label) in MODE_LABELS.items():
            mask = np.ones(len(rows), dtype=bool) if column is None else donor_obs[column].astype(str).to_numpy() == label
            n = int(mask.sum())
            if mode != "global" and n < MIN_LOCAL_CELLS_FOR_SCORE:
                raise RuntimeError(f"{mode}: donor {donor} has only {n} cells")
            model = basis[mode]
            scores = project_scores(
                raw[mask][:, model["feature_index"]].tocsr(), library[mask],
                model["mean"], model["sd"], model["loadings"],
            )
            means = scores.mean(axis=0)
            within = scores.var(axis=0, ddof=1)
            mode_means[mode].append(means)
            mode_within[mode].append(within)
            mode_counts[mode].append(n)
            donor_result[f"cells_{mode}"] = n
            donor_result[f"fraction_{mode}"] = n / len(rows)
            for factor_id, factor_mean, factor_within in zip(model["factor_ids"], means, within):
                factor_rows.append(
                    {
                        "donor_id": donor,
                        "mode": mode,
                        "factor_id": factor_id,
                        "cells": n,
                        "full_depth_mean_score": float(factor_mean),
                        "within_cell_variance": float(factor_within),
                    }
                )
        donor_rows.append(donor_result)
        if donor_number % 10 == 0 or donor_number == len(pilot):
            log(f"pilot projection: {donor_number}/{len(pilot)} donors")
    adata.file.close()
    donor_counts = pd.DataFrame(donor_rows)
    factor_summaries = pd.DataFrame(factor_rows)
    donor_counts.to_csv(args.outdir / "PILOT_DONOR_CELL_SUPPORT.csv", index=False)
    factor_summaries.to_csv(args.outdir / "PILOT_DONOR_FACTOR_SUMMARIES.csv", index=False)

    analysis_frame = pilot.merge(donor_counts, on="donor_id", how="left", validate="one_to_one")
    y_binary = (analysis_frame["disease"].astype(str).to_numpy() == SLE).astype(int)
    folds = analysis_frame["fold"].to_numpy(int)
    contracts = {}
    alignment_rows = []
    contract_rows = []
    variance_rows = []
    oof_rows = []

    log("Estimating donor-blocked disease alignments and regularized I_infinity")
    for mode in MODE_FILES:
        means = np.vstack(mode_means[mode])
        within = np.vstack(mode_within[mode])
        counts = np.asarray(mode_counts[mode], dtype=int)
        shrunken, between, within_typical = variance_components(means, within, counts)
        if mode == "global":
            h = shrunken
            coordinate_ids = basis[mode]["factor_ids"].astype(str)
        else:
            abundance = analysis_frame[f"fraction_{mode}"].to_numpy(float)[:, None]
            h = np.column_stack([abundance, shrunken])
            coordinate_ids = np.concatenate([[f"ABUNDANCE_{mode}"], basis[mode]["factor_ids"].astype(str)])
        provider = CachedRepresentation(args.crossfit_cache_dir, mode, analysis_frame["donor_id"])
        contract = disease_contract(h, y_binary, analysis_frame, folds, provider)
        (args.outdir / f"NESTED_FOLD_AUDIT_{mode}.json").write_text(json.dumps(contract["fold_audit"], indent=2)+"\n")
        contract["coordinate_ids"] = coordinate_ids
        contract["factor_between_variance"] = between
        contract["factor_within_variance"] = within_typical
        contract["within_by_donor"] = within
        if mode != "global":
            fractions = analysis_frame[f"fraction_{mode}"].to_numpy(float)
            contract["abundance_between_variance"] = float(np.var(fractions, ddof=1))
            contract["abundance_binomial_variance"] = float(np.mean(fractions * (1 - fractions)))
        contracts[mode] = contract
        ci = np.quantile(contract["bootstrap_rho"], [0.025, 0.5, 0.975])
        contract_rows.append(
            {
                "mode": mode,
                "donors": len(analysis_frame),
                "coordinates": len(coordinate_ids),
                "ridge": contract["ridge"],
                "rho_raw_in_sample": contract["rho_raw"],
                "rho_crossfitted": contract["rho_cv"],
                "rho_infinity": contract["rho_infinity"],
                "I_infinity": contract["I_infinity"],
                "OOF_AUC": contract["oof_auc"],
                "rho_bootstrap_q025": ci[0],
                "rho_bootstrap_median": ci[1],
                "rho_bootstrap_q975": ci[2],
                "shrinkage": contract["shrinkage"],
                "nuisance_columns": ";".join(contract["nuisance_names"]),
            }
        )
        beta = la.solve(
            contract["G"] + contract["ridge"] * np.eye(len(coordinate_ids)),
            contract["g_shrunk"], assume_a="pos", check_finite=False,
        )
        for index, coordinate in enumerate(coordinate_ids):
            alignment_rows.append(
                {
                    "mode": mode,
                    "coordinate_id": coordinate,
                    "coordinate_type": "abundance" if str(coordinate).startswith("ABUNDANCE_") else "RMT_factor",
                    "marginal_squared_alignment": float(contract["g_shrunk"][index] ** 2),
                    "ridge_coefficient": float(beta[index]),
                    "alignment_sign": int(np.sign(contract["g_shrunk"][index])),
                    "note": "not additive when donor-level coordinates are correlated",
                }
            )
        for factor_id, sb, sw in zip(basis[mode]["factor_ids"], between, within_typical):
            variance_rows.append(
                {
                    "mode": mode,
                    "factor_id": factor_id,
                    "between_donor_variance": float(sb),
                    "typical_within_cell_variance": float(sw),
                }
            )
        for donor, truth, prediction in zip(analysis_frame["donor_id"], y_binary, contract["oof_prediction"]):
            oof_rows.append({"mode": mode, "donor_id": donor, "disease_label": truth, "OOF_score": prediction})
        np.savez_compressed(
            args.outdir / f"DISEASE_MI_CONTRACT_{mode.upper()}.npz",
            coordinate_ids=coordinate_ids,
            G=contract["G"], g_shrunk=contract["g_shrunk"], g_raw=contract["g_raw"],
            ridge=np.asarray([contract["ridge"]]), rho_infinity=np.asarray([contract["rho_infinity"]]),
            I_infinity=np.asarray([contract["I_infinity"]]), factor_between_variance=between,
            factor_within_variance=within_typical,
        )

    contract_table = pd.DataFrame(contract_rows)
    contract_table.to_csv(args.outdir / "DISEASE_MI_CEILINGS.csv", index=False)
    pd.DataFrame(alignment_rows).to_csv(args.outdir / "DISEASE_FACTOR_ALIGNMENTS.csv", index=False)
    pd.DataFrame(variance_rows).to_csv(args.outdir / "DONOR_MEAN_VARIANCE_COMPONENTS.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(args.outdir / "DONOR_BLOCKED_DISEASE_PREDICTIONS.csv", index=False)

    q_lookup = {
        (row.mode, row.factor_id): json.loads(row.parameters_json)
        for row in q_parameters.itertuples(index=False)
    }
    count_support_rows = []
    local_support = {}
    for mode in MODE_FILES:
        if mode == "global":
            continue
        local_support[mode] = {}
        for s in S_SURFACE:
            support = local_count_support(
                mode, int(s), analysis_frame, target,
                contracts[mode]["within_by_donor"], contracts[mode]["factor_between_variance"],
                SEED + stable_hash(f"{mode}|S={s}") % 1000000,
            )
            local_support[mode][int(s)] = support
            count_support_rows.append(
                {
                    "mode": mode, "S": int(s),
                    "N_q10": support["N_q10"], "N_median": support["N_median"], "N_q90": support["N_q90"],
                    "coverage_q10": support["coverage_q10"], "coverage_median": support["coverage_median"],
                    "coverage_q90": support["coverage_q90"],
                }
            )
    pd.DataFrame(count_support_rows).to_csv(args.outdir / "DONOR_AWARE_LOCAL_COUNT_SUPPORT.csv", index=False)

    log("Combining disease alignments with RMT and donor-mean recovery")
    surface_rows = []
    target_m = len(target)
    for mode in MODE_FILES:
        contract = contracts[mode]
        factor_ids = basis[mode]["factor_ids"].astype(str)
        for s in S_SURFACE:
            if mode == "global":
                scenarios = {"deterministic": {"N": target_m * int(s), "coverage": 1.0, "noise": contract["factor_within_variance"] / s}}
            else:
                support = local_support[mode][int(s)]
                scenarios = {
                    "conservative_q10": {"N": support["N_q10"], "coverage": support["coverage_q10"], "noise": support["noise_q90"]},
                    "median": {"N": support["N_median"], "coverage": support["coverage_median"], "noise": support["noise_median"]},
                    "favorable_q90": {"N": support["N_q90"], "coverage": support["coverage_q90"], "noise": support["noise_q10"]},
                }
            for u in U_SURFACE:
                q = np.asarray([predict_model(q_lookup[(mode, factor)], np.asarray([u]))[0] for factor in factor_ids])
                for scenario, support in scenarios.items():
                    n_total = max(float(support["N"]), basis[mode]["batch_rank"] + 1)
                    c = basis[mode]["p"] / (n_total - basis[mode]["batch_rank"])
                    loading_recovery = rmt_recovery(q, c)
                    mean_reliability = contract["factor_between_variance"] / (
                        contract["factor_between_variance"] + np.asarray(support["noise"])
                    )
                    mean_reliability *= float(support["coverage"])
                    factor_recovery = np.clip(loading_recovery * mean_reliability, 0, 1)
                    if mode == "global":
                        recovery = factor_recovery
                        abundance_reliability = np.nan
                    else:
                        abundance_reliability = contract["abundance_between_variance"] / (
                            contract["abundance_between_variance"]
                            + contract["abundance_binomial_variance"] / s
                        )
                        recovery = np.concatenate([[abundance_reliability], factor_recovery])
                    rho = attenuated_rho(contract, recovery)
                    information = -0.5 * math.log1p(-rho)
                    relative = information / contract["I_infinity"] if contract["I_infinity"] > 0 else np.nan
                    surface_rows.append(
                        {
                            "mode": mode, "S": int(s), "U": float(u), "count_scenario": scenario,
                            "target_donors_M": target_m, "predicted_local_cells_N": n_total,
                            "c": c, "median_q": float(np.median(q)),
                            "median_loading_recovery": float(np.median(loading_recovery)),
                            "median_donor_mean_reliability": float(np.median(mean_reliability)),
                            "abundance_reliability": abundance_reliability,
                            "rho_disease": rho, "I_disease": information,
                            "I_infinity": contract["I_infinity"], "RI_disease": relative,
                        }
                    )
    surface = pd.DataFrame(surface_rows)
    surface.to_csv(args.outdir / "DISEASE_GLOBAL_LOCAL_RI_SURFACES.csv", index=False)

    # Monotonicity and ceiling checks are evaluated without modifying results.
    monotone = True
    for _, frame in surface.groupby(["mode", "count_scenario"], observed=True):
        pivot = frame.pivot(index="S", columns="U", values="RI_disease").sort_index().sort_index(axis=1)
        monotone &= bool((np.diff(pivot.to_numpy(), axis=0) >= -1e-8).all())
        monotone &= bool((np.diff(pivot.to_numpy(), axis=1) >= -1e-8).all())
    ceiling_ok = bool((contract_table["rho_infinity"] > 0.01).all() and (contract_table["rho_infinity"] < 1).all())
    checks = {
        "pilot_donors_exactly_78": len(pilot) == 78,
        "pilot_expression_rows_read": int(len(pilot_obs)),
        "validation_expression_rows_read": 0,
        "validation_metadata_donors": len(target),
        "donor_is_statistical_unit": True,
        "donor_projected_out": False,
        "all_four_disease_contracts": set(contract_table["mode"]) == set(MODE_FILES),
        "disease_ceiling_identifiable": ceiling_ok,
        "all_RI_finite_bounded": bool(np.isfinite(surface["RI_disease"]).all() and surface["RI_disease"].between(0, 1 + 1e-10).all()),
        "RI_surface_monotone": monotone,
        "three_local_classes_separate": surface.loc[surface["mode"] != "global", "mode"].nunique() == 3,
        "local_MI_averaged": False,
        "optimization_run": False,
        "significance_gate_used": False,
        "hidden_biological_endpoints_opened": False,
    }
    required_true = [
        checks["pilot_donors_exactly_78"], checks["validation_expression_rows_read"] == 0,
        checks["validation_metadata_donors"] == len(target), checks["donor_is_statistical_unit"],
        checks["donor_projected_out"] is False, checks["all_four_disease_contracts"],
        checks["disease_ceiling_identifiable"], checks["all_RI_finite_bounded"],
        checks["RI_surface_monotone"], checks["three_local_classes_separate"],
        checks["local_MI_averaged"] is False, checks["optimization_run"] is False,
        checks["significance_gate_used"] is False, checks["hidden_biological_endpoints_opened"] is False,
    ]
    status = "PASS_DISEASE_MI" if all(required_true) else "HOLD_DISEASE_MI"
    summary = {
        "status": status,
        "pilot_donors": 78,
        "pilot_expression_rows_read": int(len(pilot_obs)),
        "validation_expression_rows_read": 0,
        "target_metadata_donors": len(target),
        "target_scope": args.target_scope,
        "mode_results": contract_table.to_dict(orient="records"),
        "checks": checks,
        "formulas": {
            "target": "Y=donor SLE/healthy label",
            "invariant_rho": "rho(r)=g_r' [D_r^(1/2) G D_r^(1/2)+I-D_r+lambda I]^{-1} g_r",
            "MI": "I=-0.5 log(1-rho)",
            "RI": "RI(S,U)=I(S,U)/I_infinity",
            "abundance_reliability": "sigma_p^2/[sigma_p^2+E{p(1-p)}/S]",
            "factor_recovery": "Theta_R(q_B(U),c) times donor-mean reliability",
        },
    }
    (args.outdir / "STEP5_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (args.outdir / "STEP5_STATUS.txt").write_text(status + "\n")
    report = [
        "# SLE disease application: Step 5 donor-aware disease MI",
        "", f"**Decision: {status}**", "",
        f"Full-depth expression was read for {len(pilot)} pilot donors ({len(pilot_obs):,} primary-state cells). Hidden validation expression rows read: 0.",
        "", "## Disease-information ceilings", "",
    ]
    for row in contract_rows:
        report.append(
            f"- {row['mode']}: coordinates={row['coordinates']}, OOF AUC={row['OOF_AUC']:.3f}, "
            f"cross-fitted rho={row['rho_crossfitted']:.4f}, rho_infinity={row['rho_infinity']:.4f}, "
            f"I_infinity={row['I_infinity']:.4f}."
        )
    report += [
        "", "Global and each of the three Local disease-information surfaces are stored separately. Local blocks contain class abundance plus class-specific RNA RMT factors. No Local MI average was formed.",
        "", "The denominator is the nuisance-adjusted, cross-fitted disease information under perfect recovery of these same pilot-frozen directions; it is not full pilot RNA and not the maximum observed grid point.",
        "", "No optimization, significance gate, hidden endpoint test, or validation expression access occurred in this step.",
    ]
    (args.outdir / "STEP5_REPORT.md").write_text("\n".join(report) + "\n")
    (args.outdir / "ACCESS_AUDIT.txt").write_text(
        f"scope=78_pilot_donors_all_primary_state_cells\n"
        f"pilot_raw_rows_read={len(pilot_obs)}\n"
        "validation_raw_rows_read=0\n"
        f"target_metadata_donors_read={len(target)}\n"
        "donor_projected_out=FALSE\n"
        "optimization_run=FALSE\n"
        "significance_gate_used=FALSE\n"
        "hidden_biological_endpoints_opened=FALSE\n"
    )
    files = sorted(path for path in args.outdir.iterdir() if path.is_file() and path.name != "CHECKSUMS.sha256")
    with (args.outdir / "CHECKSUMS.sha256").open("w") as handle:
        for path in files:
            handle.write(f"{sha256(path)}  {path.name}\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
