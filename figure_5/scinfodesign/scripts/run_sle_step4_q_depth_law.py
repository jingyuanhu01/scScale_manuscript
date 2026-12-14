#!/usr/bin/env python3
"""Step 4: pilot-only q(U) estimation and RMT recovery surfaces.

This step uses only the 78 frozen pilot donors and the four Step-3 bases.
It creates expression-blind nested cell samples, nested binomial UMI thinnings,
projects them into the frozen reference bases, and estimates the population
spike strengths q_k(U). Disease labels are protected during technical-batch
residualization but are not used as a prediction target; disease MI,
optimization, and hidden validation are explicitly forbidden here.

The fixed-basis moment equation is used for q estimation:

    lambda_proj,k(U) = 1 + theta_ref,k * q_k^B(U).

This is deliberately distinct from the sample-outlier equation. The latter is
used only after q is fitted, to calculate recovery at aspect ratio c:

    lambda_out = (1+q)(1+c/q),
    Theta_R(q,c) = (q^2-c)/(q(q+1))  if q > sqrt(c), else 0.

Keeping those two roles separate avoids both eigenvalue-rank switching and the
invalid use of the outlier equation for a Rayleigh quotient along fixed V_ref.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.linalg as la
import scipy.sparse as sp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from sklearn.isotonic import IsotonicRegression


SEED = 20260820
SLE = "systemic lupus erythematosus"
CONTROL = "normal"
S_GRID = (100, 200, 300, 450)
U_GRID = (250, 500, 750, 1000, 1500, 2000, 2500, 3000)
REPEATS = 3
FOLDS = 5
SCALE_FACTOR = 10000.0
NULL_DIRECTIONS = 32
MIN_CELLS_FOR_SPECTRUM = 40
MIN_DISTINCT_DEPTHS = 6
CV_MEDIAN_GATE = 0.20
CV_P90_GATE = 0.40
S_INVARIANCE_MEDIAN_GATE = 0.30
EXPECTED_STEP2_SHA = "e2f8c4c8b6680a8858d485ffa76e06a0f1556e8c2a646d56d156f62042eefc58"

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


def stable_hash(text: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big"
    )


def donor_folds(manifest: pd.DataFrame) -> dict[str, int]:
    result: dict[str, int] = {}
    for _, frame in manifest.groupby(["disease", "ancestry"], observed=True):
        donors = sorted(
            frame["donor_id"].astype(str),
            key=lambda donor: (stable_hash(f"step4-fold|{donor}"), donor),
        )
        for position, donor in enumerate(donors):
            result[donor] = position % FOLDS
    return result


def protected_batch_basis(metadata: pd.DataFrame) -> tuple[np.ndarray, int]:
    """Return technical processing-cohort directions orthogonal to biology."""
    n = len(metadata)
    age = metadata["age"].to_numpy(float)
    age = (age - np.nanmean(age)) / max(float(np.nanstd(age)), 1e-12)
    protected = np.column_stack(
        [
            np.ones(n),
            (metadata["disease"].astype(str).to_numpy() == SLE).astype(float),
            (metadata["ancestry"].astype(str).to_numpy() == "Asian").astype(float),
            (metadata["sex"].astype(str).to_numpy() == "male").astype(float),
            age,
        ]
    )
    batch = np.column_stack(
        [
            (metadata["Processing_Cohort"].to_numpy(int) == level).astype(float)
            for level in (1, 2, 3, 4)
        ]
    )
    batch_perp = batch - protected @ (np.linalg.pinv(protected) @ batch)
    q, r, _ = la.qr(batch_perp, mode="economic", pivoting=True, check_finite=False)
    diagonal = np.abs(np.diag(r))
    rank = int(np.sum(diagonal > (diagonal.max() if len(diagonal) else 0.0) * 1e-10))
    return q[:, :rank] if rank else np.zeros((n, 0)), rank


def frozen_null_directions(loadings: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Deterministic noise directions orthogonal to retained reference factors."""
    rng = np.random.default_rng(seed)
    p = loadings.shape[0]
    count = min(count, p - loadings.shape[1])
    trial = rng.standard_normal((p, count + 8))
    trial -= loadings @ (loadings.T @ trial)
    q, _ = np.linalg.qr(trial, mode="reduced")
    q -= loadings @ (loadings.T @ q)
    q, _ = np.linalg.qr(q, mode="reduced")
    return q[:, :count]


def log_normalize_selected(counts: sp.csr_matrix, total_umi: np.ndarray) -> sp.csr_matrix:
    result = counts.astype(np.float32, copy=True)
    result = result.multiply((SCALE_FACTOR / total_umi)[:, None]).tocsr()
    np.log1p(result.data, out=result.data)
    result.eliminate_zeros()
    return result


@dataclass
class ModeModel:
    mode: str
    feature_union_positions: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    loadings: np.ndarray
    nulls: np.ndarray
    factor_ids: np.ndarray
    theta_reference: np.ndarray
    p: int


def project_mode(
    union_counts: sp.csr_matrix,
    total_umi: np.ndarray,
    row_mask: np.ndarray,
    model: ModeModel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keep = row_mask & (total_umi > 0)
    counts = union_counts[keep][:, model.feature_union_positions]
    normalized = log_normalize_selected(counts, total_umi[keep])
    directions = np.column_stack([model.loadings, model.nulls])
    weighted = directions / model.sd[:, None]
    offset = (model.mean / model.sd) @ directions
    scores = np.asarray(normalized @ weighted, dtype=np.float64) - offset[None, :]
    k = model.loadings.shape[1]
    return scores[:, :k], scores[:, k:], keep


def estimate_q(
    factor_scores: np.ndarray,
    null_scores: np.ndarray,
    metadata: pd.DataFrame,
    theta_reference: np.ndarray,
    p: int,
) -> dict[str, np.ndarray | float | int]:
    n = len(metadata)
    if n < MIN_CELLS_FOR_SPECTRUM:
        raise ValueError("too few cells")
    combined = np.column_stack([factor_scores, null_scores])
    combined -= combined.mean(axis=0, keepdims=True)
    uncorrected = combined.copy()
    q_batch, batch_rank = protected_batch_basis(metadata)
    if batch_rank:
        combined -= q_batch @ (q_batch.T @ combined)
    n_effective = n - batch_rank
    if n_effective <= 2:
        raise ValueError("nonpositive effective sample size")
    corrected_var = np.sum(combined * combined, axis=0) / n_effective
    uncorrected_var = np.sum(uncorrected * uncorrected, axis=0) / n
    k = factor_scores.shape[1]
    tau2 = float(np.median(corrected_var[k:]))
    tau2_uncorrected = float(np.median(uncorrected_var[k:]))
    if not np.isfinite(tau2) or tau2 <= 1e-12:
        raise ValueError("invalid projected noise scale")
    lambda_projected = corrected_var[:k] / tau2
    q_observed = np.maximum((lambda_projected - 1.0) / theta_reference, 0.0)
    lambda_uncorrected = uncorrected_var[:k] / max(tau2_uncorrected, 1e-12)
    q_uncorrected = np.maximum((lambda_uncorrected - 1.0) / theta_reference, 0.0)
    h_batch = np.divide(
        q_observed,
        q_uncorrected,
        out=np.ones_like(q_observed),
        where=q_uncorrected > 1e-10,
    )
    h_batch = np.clip(h_batch, 0.0, 2.0)
    c = p / n_effective
    bbp = q_observed > math.sqrt(c)
    theta = np.zeros_like(q_observed)
    theta[bbp] = (q_observed[bbp] ** 2 - c) / (
        q_observed[bbp] * (q_observed[bbp] + 1.0)
    )
    lambda_outlier = np.full_like(q_observed, np.nan)
    positive = q_observed > 0
    lambda_outlier[positive] = (1.0 + q_observed[positive]) * (
        1.0 + c / q_observed[positive]
    )
    return {
        "n_cells": n,
        "batch_rank": batch_rank,
        "n_effective": n_effective,
        "c": c,
        "tau2_projected": tau2,
        "lambda_projected": lambda_projected,
        "q_observed": q_observed,
        "q_uncorrected": q_uncorrected,
        "h_batch": h_batch,
        "BBP_active": bbp,
        "theta_R_observed": theta,
        "lambda_outlier_predicted": lambda_outlier,
    }


def fit_linear(x: np.ndarray, y: np.ndarray) -> dict[str, object]:
    design = np.column_stack([np.ones(len(x)), x / 1000.0])
    result = least_squares(
        lambda beta: design @ beta - y,
        x0=np.asarray([max(float(np.min(y)), 0.0), max(float(np.ptp(y)), 0.1)]),
        bounds=(np.zeros(2), np.full(2, np.inf)),
        max_nfev=3000,
    )
    return {"model": "linear", "a": float(result.x[0]), "b": float(result.x[1] / 1000.0)}


def fit_hill(x: np.ndarray, y: np.ndarray) -> dict[str, object]:
    ymax = max(float(np.max(y)), 0.1)
    starts = [
        [max(float(np.min(y)), 0.0), ymax, 500.0, 1.0],
        [max(float(np.min(y)), 0.0), ymax * 2, 1500.0, 1.0],
        [0.0, ymax * 2, 3000.0, 1.5],
    ]
    best = None
    upper = np.asarray([max(5 * ymax, 10.0), max(20 * ymax, 20.0), 50000.0, 3.0])
    lower = np.asarray([0.0, 0.0, 25.0, 0.30])
    for start in starts:
        x0 = np.minimum(np.maximum(np.asarray(start), lower + 1e-8), upper - 1e-8)
        result = least_squares(
            lambda beta: beta[0]
            + beta[1] * np.power(x, beta[3]) / (np.power(beta[2], beta[3]) + np.power(x, beta[3]))
            - y,
            x0=x0,
            bounds=(lower, upper),
            max_nfev=10000,
        )
        loss = float(np.sum(result.fun * result.fun))
        if best is None or loss < best[0]:
            best = (loss, result.x)
    assert best is not None
    beta = best[1]
    return {
        "model": "hill",
        "a": float(beta[0]),
        "g": float(beta[1]),
        "K": float(beta[2]),
        "gamma": float(beta[3]),
    }


def fit_pchip(x: np.ndarray, y: np.ndarray) -> dict[str, object]:
    frame = pd.DataFrame({"x": x, "y": y}).groupby("x", as_index=False)["y"].median()
    xx = frame["x"].to_numpy(float)
    yy = frame["y"].to_numpy(float)
    if len(xx) < 2:
        return {"model": "pchip", "knots_x": xx.tolist(), "knots_y": yy.tolist()}
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
    yy = iso.fit_transform(xx, yy)
    return {"model": "pchip", "knots_x": xx.tolist(), "knots_y": yy.tolist()}


def fit_model(name: str, x: np.ndarray, y: np.ndarray) -> dict[str, object]:
    if name == "linear":
        return fit_linear(x, y)
    if name == "hill":
        return fit_hill(x, y)
    if name == "pchip":
        return fit_pchip(x, y)
    raise KeyError(name)


def predict_model(model: dict[str, object], x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    name = str(model["model"])
    if name == "linear":
        return np.maximum(float(model["a"]) + float(model["b"]) * x, 0.0)
    if name == "hill":
        gamma = float(model["gamma"])
        return np.maximum(
            float(model["a"])
            + float(model["g"]) * np.power(x, gamma)
            / (np.power(float(model["K"]), gamma) + np.power(x, gamma)),
            0.0,
        )
    xx = np.asarray(model["knots_x"], dtype=float)
    yy = np.asarray(model["knots_y"], dtype=float)
    if len(xx) == 1:
        return np.repeat(yy[0], len(x))
    interpolator = PchipInterpolator(xx, yy, extrapolate=False)
    clipped = np.clip(x, xx[0], xx[-1])
    return np.maximum(np.asarray(interpolator(clipped), dtype=float), 0.0)


def aggregate_depth(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    grouped = (
        rows.groupby("requested_U", as_index=False)
        .agg(achieved_U=("achieved_global_U", "median"), q=("q_observed", "median"))
        .sort_values("achieved_U")
    )
    grouped = grouped.groupby("achieved_U", as_index=False)["q"].median()
    return grouped["achieved_U"].to_numpy(float), grouped["q"].to_numpy(float)


def choose_models(observations: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_names = ("linear", "hill", "pchip")
    cv_rows = []
    parameter_rows = []
    for (mode, factor_id), factor in observations.groupby(["mode", "factor_id"], observed=True):
        for fold in range(FOLDS):
            train_name = f"train_fold_{fold}"
            test_name = f"holdout_fold_{fold}"
            for depth in U_GRID:
                train = factor.loc[
                    (factor["split"] == train_name)
                    & (factor["S"] == max(S_GRID))
                    & (factor["requested_U"] != depth)
                ]
                test = factor.loc[
                    (factor["split"] == test_name)
                    & (factor["S"] == max(S_GRID))
                    & (factor["requested_U"] == depth)
                ]
                if train.empty or test.empty:
                    continue
                x_train, y_train = aggregate_depth(train)
                if len(x_train) < 4:
                    continue
                for name in model_names:
                    try:
                        fitted = fit_model(name, x_train, y_train)
                        # Hierarchical random-amplitude calibration. The held-out
                        # donor fold may have a different overall factor strength;
                        # learn that offset only from its other requested depths.
                        # The held-out depth remains untouched.
                        calibration = factor.loc[
                            (factor["split"] == test_name)
                            & (factor["S"] == max(S_GRID))
                            & (factor["requested_U"] != depth)
                        ]
                        calibration_prediction = predict_model(
                            fitted, calibration["achieved_global_U"].to_numpy(float)
                        )
                        fold_offset = float(
                            np.median(
                                np.log1p(calibration["q_observed"].to_numpy(float))
                                - np.log1p(calibration_prediction)
                            )
                        )
                        population_prediction = predict_model(
                            fitted, test["achieved_global_U"].to_numpy(float)
                        )
                        prediction = np.maximum(
                            np.expm1(np.log1p(population_prediction) + fold_offset), 0.0
                        )
                    except Exception:
                        continue
                    error = np.abs(
                        np.log1p(prediction) - np.log1p(test["q_observed"].to_numpy(float))
                    )
                    for value in error:
                        cv_rows.append(
                            {
                                "mode": mode,
                                "factor_id": factor_id,
                                "model": name,
                                "heldout_fold": fold,
                                "heldout_requested_U": depth,
                                "heldout_fold_log1p_offset": fold_offset,
                                "absolute_log_error": float(value),
                            }
                        )
        cv = pd.DataFrame(cv_rows)
        current = cv.loc[(cv["mode"] == mode) & (cv["factor_id"] == factor_id)]
        scores = []
        for name in model_names:
            error = current.loc[current["model"] == name, "absolute_log_error"].to_numpy(float)
            if not len(error):
                scores.append((name, np.inf, np.inf, 0))
            else:
                scores.append((name, float(np.median(error)), float(np.quantile(error, 0.90)), len(error)))
        score_map = {name: (median, p90, count) for name, median, p90, count in scores}
        best_median = min(value[0] for value in score_map.values())
        best_p90 = min(value[1] for value in score_map.values())
        chosen = None
        for name in model_names:
            median, p90, count = score_map[name]
            if count and median <= best_median * 1.05 + 0.005 and p90 <= best_p90 + 0.03:
                chosen = name
                break
        if chosen is None:
            chosen = min(model_names, key=lambda name: (score_map[name][0], score_map[name][1]))
        final_rows = factor.loc[(factor["split"] == "all") & (factor["S"] == max(S_GRID))]
        x_final, y_final = aggregate_depth(final_rows)
        fitted = fit_model(chosen, x_final, y_final)
        prediction = predict_model(fitted, x_final)
        final_error = np.abs(np.log1p(prediction) - np.log1p(y_final))
        median, p90, count = score_map[chosen]
        parameter_rows.append(
            {
                "mode": mode,
                "factor_id": factor_id,
                "selected_model": chosen,
                "cv_median_absolute_log_error": median,
                "cv_p90_absolute_log_error": p90,
                "cv_predictions": count,
                "final_median_absolute_log_error": float(np.median(final_error)),
                "distinct_achieved_depths": int(len(np.unique(np.round(x_final, 6)))),
                "training_U_min": float(np.min(x_final)),
                "training_U_max": float(np.max(x_final)),
                "parameters_json": json.dumps(fitted, sort_keys=True),
            }
        )
    return pd.DataFrame(parameter_rows), pd.DataFrame(cv_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--step3-dir", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    args = parser.parse_args()
    if args.outdir.exists() and any(args.outdir.iterdir()):
        raise RuntimeError("immutable Step 4 output directory is not empty")
    args.outdir.mkdir(parents=True, exist_ok=True)
    if sha256(args.manifest) != EXPECTED_STEP2_SHA:
        raise RuntimeError("frozen Step-2 donor manifest checksum mismatch")
    if (args.step3_dir / "STEP3_STATUS.txt").read_text().strip() != "PASS_RMT_REFERENCE":
        raise RuntimeError("Step 3 is not in PASS_RMT_REFERENCE state")

    protocol = {
        "version": "SLE_STEP4_Q_DEPTH_V2_REFERENCE_PROVENANCE",
        "step3_summary_sha256": sha256(args.step3_dir / "STEP3_SUMMARY.json"),
        "seed": SEED,
        "scope": "78 frozen pilot donors; Step-3 global reference cells only",
        "S_grid": list(S_GRID),
        "requested_U_grid": list(U_GRID),
        "repeats": REPEATS,
        "nested_cells": True,
        "nested_binomial_thinning": True,
        "factor_identity": "direct projection into frozen V_ref; no new SVD",
        "q_estimator": "fixed-basis Rayleigh moment lambda_proj=1+theta_ref*q_B",
        "recovery": "Theta_R(q,c) with c=p/(n-b) and BBP q>sqrt(c)",
        "model_candidates": ["linear", "Hill", "monotone PCHIP"],
        "model_selection": "hierarchical joint donor-fold and requested-depth holdout; fold amplitude learned from its non-held-out depths; simplest curve within tolerance",
        "factor_gate": "retain only factors with >=6 depths, CV median log error <=0.20 and CV p90 <=0.40; applied without Y",
        "disease_label_target_used": False,
        "disease_MI_computed": False,
        "optimization_run": False,
        "validation_expression_rows_permitted": 0,
    }
    (args.outdir / "STEP4_PROTOCOL_LOCK.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n"
    )

    manifest = pd.read_csv(args.manifest)
    manifest["donor_id"] = manifest["donor_id"].astype(str)
    pilot = manifest.loc[manifest["role"] == "pilot"].copy()
    validation_ids = set(
        manifest.loc[manifest["role"] == "sealed_validation", "donor_id"].astype(str)
    )
    if len(pilot) != 78 or pilot["disease"].value_counts().to_dict() != {SLE: 39, CONTROL: 39}:
        raise RuntimeError("pilot donor contract failed")
    fold_map = donor_folds(pilot)

    reference = pd.read_csv(args.step3_dir / "REFERENCE_CELL_MANIFEST.csv")
    reference["donor_id"] = reference["donor_id"].astype(str)
    reference = reference.loc[reference["mode"] == "global"].copy()
    if len(reference) != 78 * 450 or set(reference["donor_id"]) != set(pilot["donor_id"]):
        raise RuntimeError("global reference-cell contract failed")
    if set(reference["donor_id"]) & validation_ids:
        raise RuntimeError("validation donor crossed raw-row firewall")

    log("Opening H5AD metadata and pilot-only frozen reference rows")
    adata = ad.read_h5ad(args.h5ad, backed="r")
    obs_columns = [
        "donor_id", "disease", "disease_state", "self_reported_ethnicity", "sex",
        "development_stage", "Processing_Cohort", "author_cell_type", "ct_cov",
    ]
    obs_all = adata.obs[obs_columns].copy()
    obs_all["donor_id"] = obs_all["donor_id"].astype(str)
    obs_all["ancestry"] = obs_all["self_reported_ethnicity"].astype(str)
    obs_all["age"] = (
        obs_all["development_stage"].astype(str)
        .str.extract(r"([0-9]+(?:\.[0-9]+)?)")[0].astype(float)
    )
    obs_all["Processing_Cohort"] = obs_all["Processing_Cohort"].astype(float).astype(int)
    rows = reference["raw_row"].to_numpy(np.int64)
    cell_meta = obs_all.iloc[rows].reset_index().rename(columns={"index": "cell_id"})
    cell_meta["raw_row"] = rows
    if set(cell_meta["donor_id"]) != set(pilot["donor_id"]) or set(cell_meta["donor_id"]) & validation_ids:
        raise RuntimeError("pilot cell firewall failed")
    if not (cell_meta.groupby("donor_id", observed=True).size() == 450).all():
        raise RuntimeError("each pilot donor must contribute exactly 450 global cells")

    log("Loading frozen bases and constructing a union feature matrix")
    basis_payloads = {}
    union_features: list[str] = []
    for mode, filename in MODE_FILES.items():
        payload = np.load(args.step3_dir / filename, allow_pickle=True)
        basis_payloads[mode] = {key: payload[key] for key in payload.files}
        union_features.extend(map(str, payload["features"]))
    union_features = sorted(set(union_features))
    raw_names = np.asarray(adata.raw.var_names.astype(str))
    raw_lookup = {name: index for index, name in enumerate(raw_names)}
    if any(feature not in raw_lookup for feature in union_features):
        raise RuntimeError("a frozen feature is absent from raw.X")
    union_indices = np.asarray([raw_lookup[x] for x in union_features], dtype=np.int64)
    union_lookup = {feature: index for index, feature in enumerate(union_features)}

    models: dict[str, ModeModel] = {}
    for mode, payload in basis_payloads.items():
        positions = np.asarray([union_lookup[str(x)] for x in payload["features"]], dtype=np.int64)
        loadings = np.asarray(payload["loadings"], dtype=np.float64)
        nulls = frozen_null_directions(
            loadings, NULL_DIRECTIONS, SEED + stable_hash(mode) % 100000
        )
        models[mode] = ModeModel(
            mode=mode,
            feature_union_positions=positions,
            mean=np.asarray(payload["mean"], dtype=np.float64),
            sd=np.asarray(payload["sd"], dtype=np.float64),
            loadings=loadings,
            nulls=nulls,
            factor_ids=np.asarray(payload["factor_ids"], dtype=str),
            theta_reference=np.asarray(payload["theta_R_reference"], dtype=np.float64),
            p=len(positions),
        )

    log("Reading only 35,100 pilot rows from raw.X")
    raw_selected = adata.raw.X[rows, :].tocsr()
    full_library = np.asarray(raw_selected.sum(axis=1)).ravel().astype(np.int64)
    union_counts_full = raw_selected[:, union_indices].tocsr().astype(np.int64)
    union_library = np.asarray(union_counts_full.sum(axis=1)).ravel().astype(np.int64)
    other_full = full_library - union_library
    if np.any(other_full < 0) or np.any(full_library <= 0):
        raise RuntimeError("invalid raw UMI accounting")
    del raw_selected
    adata.file.close()
    gc.collect()

    global_full_mean = float(np.mean(full_library))
    absolute_probabilities = {
        depth: min(1.0, float(depth) / global_full_mean) for depth in U_GRID
    }
    log(f"Pilot full-depth anchor mean: {global_full_mean:.3f} UMI/cell")

    order_rows = []
    depth_rows = []
    observation_rows = []
    donor_array = cell_meta["donor_id"].astype(str).to_numpy()
    fold_array = np.asarray([fold_map[x] for x in donor_array], dtype=int)

    for repeat in range(REPEATS):
        rank = np.zeros(len(cell_meta), dtype=np.int32)
        for donor in sorted(set(donor_array)):
            index = np.flatnonzero(donor_array == donor)
            ordered = sorted(
                index,
                key=lambda i: (
                    stable_hash(f"step4-cell|repeat={repeat}|{donor}|{cell_meta.loc[i, 'cell_id']}"),
                    str(cell_meta.loc[i, "cell_id"]),
                ),
            )
            rank[np.asarray(ordered, dtype=int)] = np.arange(1, len(ordered) + 1)
            for i in ordered:
                order_rows.append(
                    {
                        "repeat": repeat,
                        "donor_id": donor,
                        "cell_id": str(cell_meta.loc[i, "cell_id"]),
                        "raw_row": int(cell_meta.loc[i, "raw_row"]),
                        "nested_rank": int(rank[i]),
                    }
                )

        rng = np.random.default_rng(SEED + 1009 * repeat)
        current_union = union_counts_full.copy()
        current_other = other_full.copy()
        previous_probability = 1.0
        for requested_u in sorted(U_GRID, reverse=True):
            absolute_probability = absolute_probabilities[requested_u]
            conditional = absolute_probability / previous_probability
            if conditional < 1.0 - 1e-15:
                row_probability = np.repeat(
                    np.full(len(current_union.indptr) - 1, conditional, dtype=float),
                    np.diff(current_union.indptr),
                )
                current_union.data = rng.binomial(
                    current_union.data.astype(np.int64, copy=False), row_probability
                ).astype(np.int64, copy=False)
                current_union.eliminate_zeros()
                current_other = rng.binomial(current_other, conditional).astype(np.int64)
            previous_probability = absolute_probability
            total_umi = np.asarray(current_union.sum(axis=1)).ravel().astype(np.int64) + current_other

            score_cache = {}
            keep_cache = {}
            for mode, model in models.items():
                column, label = MODE_LABELS[mode]
                base_mask = np.ones(len(cell_meta), dtype=bool)
                if column is not None:
                    base_mask = cell_meta[column].astype(str).to_numpy() == label
                factors, nulls, positive_mask = project_mode(
                    current_union, total_umi, base_mask, model
                )
                score_cache[mode] = (factors, nulls)
                keep_cache[mode] = positive_mask

            for s in S_GRID:
                global_mask = (rank <= s) & (total_umi > 0)
                achieved_global = float(np.mean(total_umi[global_mask]))
                depth_rows.append(
                    {
                        "repeat": repeat,
                        "S": s,
                        "requested_U": requested_u,
                        "absolute_thinning_probability": absolute_probability,
                        "achieved_global_U": achieved_global,
                        "full_anchor_U": float(np.mean(full_library[rank <= s])),
                        "zero_library_cells": int(np.sum((rank <= s) & (total_umi <= 0))),
                    }
                )
                for mode, model in models.items():
                    positive_mask = keep_cache[mode]
                    selected_original = positive_mask & (rank <= s)
                    local_position = np.flatnonzero(selected_original[positive_mask])
                    if len(local_position) < MIN_CELLS_FOR_SPECTRUM:
                        continue
                    factor_scores, null_scores = score_cache[mode]
                    metadata = cell_meta.loc[selected_original, [
                        "donor_id", "disease", "ancestry", "sex", "age", "Processing_Cohort"
                    ]].reset_index(drop=True)
                    achieved_mode = float(np.mean(total_umi[selected_original]))
                    subsets: list[tuple[str, np.ndarray]] = [
                        ("all", np.ones(len(metadata), dtype=bool))
                    ]
                    if s == max(S_GRID):
                        local_folds = fold_array[selected_original]
                        for fold in range(FOLDS):
                            subsets.append((f"train_fold_{fold}", local_folds != fold))
                            subsets.append((f"holdout_fold_{fold}", local_folds == fold))
                    for split, subset in subsets:
                        if int(subset.sum()) < MIN_CELLS_FOR_SPECTRUM:
                            continue
                        try:
                            estimate = estimate_q(
                                factor_scores[local_position][subset],
                                null_scores[local_position][subset],
                                metadata.loc[subset].reset_index(drop=True),
                                model.theta_reference,
                                model.p,
                            )
                        except ValueError:
                            continue
                        for factor_index, factor_id in enumerate(model.factor_ids):
                            observation_rows.append(
                                {
                                    "mode": mode,
                                    "factor_id": factor_id,
                                    "repeat": repeat,
                                    "S": s,
                                    "requested_U": requested_u,
                                    "achieved_global_U": achieved_global,
                                    "achieved_mode_U": achieved_mode,
                                    "split": split,
                                    "n_cells": int(estimate["n_cells"]),
                                    "batch_rank": int(estimate["batch_rank"]),
                                    "n_effective": int(estimate["n_effective"]),
                                    "p_X": model.p,
                                    "c": float(estimate["c"]),
                                    "tau2_projected": float(estimate["tau2_projected"]),
                                    "lambda_projected": float(estimate["lambda_projected"][factor_index]),
                                    "q_observed": float(estimate["q_observed"][factor_index]),
                                    "q_uncorrected": float(estimate["q_uncorrected"][factor_index]),
                                    "h_batch_observed": float(estimate["h_batch"][factor_index]),
                                    "BBP_active_observed": bool(estimate["BBP_active"][factor_index]),
                                    "theta_R_observed": float(estimate["theta_R_observed"][factor_index]),
                                    "lambda_outlier_predicted": float(estimate["lambda_outlier_predicted"][factor_index]),
                                }
                            )
            del score_cache, keep_cache
            gc.collect()
            log(f"repeat {repeat + 1}/{REPEATS}: completed requested U={requested_u}")

    order = pd.DataFrame(order_rows)
    depth_audit = pd.DataFrame(depth_rows)
    observations = pd.DataFrame(observation_rows)
    order.to_csv(args.outdir / "NESTED_CELL_ORDER.csv", index=False)
    depth_audit.to_csv(args.outdir / "DEPTH_GRID_AUDIT.csv", index=False)
    observations.to_csv(args.outdir / "Q_OBSERVATIONS.csv", index=False)
    del order_rows, observation_rows
    gc.collect()

    log("Selecting q(U) laws with joint donor/depth blocked cross-validation")
    parameters, cv = choose_models(observations)
    parameters.to_csv(args.outdir / "Q_MODEL_PARAMETERS.csv", index=False)
    cv.to_csv(args.outdir / "Q_MODEL_CV.csv", index=False)
    factor_pass = (
        (parameters["distinct_achieved_depths"] >= MIN_DISTINCT_DEPTHS)
        & (parameters["cv_median_absolute_log_error"] <= CV_MEDIAN_GATE)
        & (parameters["cv_p90_absolute_log_error"] <= CV_P90_GATE)
    )
    parameters_with_gate = parameters.copy()
    parameters_with_gate["quality_gate_pass"] = factor_pass
    parameters_with_gate["downstream_eligible"] = factor_pass
    parameters_with_gate.to_csv(args.outdir / "Q_MODEL_PARAMETERS.csv", index=False)

    model_lookup = {
        (row.mode, row.factor_id): json.loads(row.parameters_json)
        for row in parameters.itertuples(index=False)
    }
    surface = observations.loc[observations["split"] == "all"].copy()
    surface["q_fitted"] = [
        float(predict_model(model_lookup[(row.mode, row.factor_id)], np.asarray([row.achieved_global_U]))[0])
        for row in surface.itertuples(index=False)
    ]
    eligibility = parameters_with_gate.set_index(["mode", "factor_id"])["downstream_eligible"]
    surface["downstream_eligible"] = [
        bool(eligibility.loc[(row.mode, row.factor_id)])
        for row in surface.itertuples(index=False)
    ]
    surface["BBP_active_fitted"] = surface["q_fitted"] > np.sqrt(surface["c"])
    surface["theta_R_fitted"] = 0.0
    active = surface["BBP_active_fitted"].to_numpy(bool)
    q = surface.loc[active, "q_fitted"].to_numpy(float)
    c = surface.loc[active, "c"].to_numpy(float)
    surface.loc[active, "theta_R_fitted"] = (q * q - c) / (q * (q + 1.0))
    surface.to_csv(args.outdir / "PILOT_RMT_RECOVERY_SURFACE.csv", index=False)

    invariance_rows = []
    for (mode, factor_id, s), frame in surface.groupby(["mode", "factor_id", "S"], observed=True):
        error = np.abs(
            np.log1p(frame["q_observed"].to_numpy(float))
            - np.log1p(frame["q_fitted"].to_numpy(float))
        )
        invariance_rows.append(
            {
                "mode": mode,
                "factor_id": factor_id,
                "S": s,
                "median_absolute_log_error": float(np.median(error)),
                "p90_absolute_log_error": float(np.quantile(error, 0.90)),
            }
        )
    invariance = pd.DataFrame(invariance_rows)
    invariance.to_csv(args.outdir / "Q_CELL_INVARIANCE_AUDIT.csv", index=False)

    model_counts = parameters.groupby(["mode", "selected_model"], observed=True).size().rename("factors").reset_index()
    max_s_invariance = invariance.loc[invariance["S"] == max(S_GRID), "median_absolute_log_error"]
    checks = {
        "pilot_donors_exactly_78": len(pilot) == 78,
        "validation_expression_rows_read": 0,
        "disease_label_target_used": False,
        "disease_MI_computed": False,
        "optimization_run": False,
        "nested_cell_counts_exact": bool(
            all(
                (pd.DataFrame(order).loc[pd.DataFrame(order)["nested_rank"] <= s]
                 .groupby(["repeat", "donor_id"], observed=True).size() == s).all()
                for s in S_GRID
            )
        ),
        "all_modes_present": set(parameters["mode"]) == set(MODE_FILES),
        "all_factors_have_models": len(parameters) == sum(len(model.factor_ids) for model in models.values()),
        "all_factors_have_six_depths": bool((parameters["distinct_achieved_depths"] >= MIN_DISTINCT_DEPTHS).all()),
        "factor_CV_gate_applied_without_Y": True,
        "each_mode_retains_at_least_80pct": bool(
            parameters_with_gate.groupby("mode", observed=True)["downstream_eligible"].mean().ge(0.80).all()
        ),
        "global_retains_at_least_three": int(
            parameters_with_gate.loc[parameters_with_gate["mode"] == "global", "downstream_eligible"].sum()
        ) >= 3,
        "each_local_retains_at_least_one": bool(
            parameters_with_gate.loc[parameters_with_gate["mode"] != "global"]
            .groupby("mode", observed=True)["downstream_eligible"].sum().ge(1).all()
        ),
        "maxS_q_invariance_gate": bool((max_s_invariance <= S_INVARIANCE_MEDIAN_GATE).all()),
        "recovery_bounded": bool(surface["theta_R_fitted"].between(0, 1).all()),
    }
    required = [
        checks["pilot_donors_exactly_78"],
        checks["validation_expression_rows_read"] == 0,
        checks["disease_label_target_used"] is False,
        checks["disease_MI_computed"] is False,
        checks["optimization_run"] is False,
        checks["nested_cell_counts_exact"],
        checks["all_modes_present"],
        checks["all_factors_have_models"],
        checks["all_factors_have_six_depths"],
        checks["factor_CV_gate_applied_without_Y"],
        checks["each_mode_retains_at_least_80pct"],
        checks["global_retains_at_least_three"],
        checks["each_local_retains_at_least_one"],
        checks["maxS_q_invariance_gate"],
        checks["recovery_bounded"],
    ]
    status = "PASS_Q_DEPTH_MODEL" if all(required) else "HOLD_Q_DEPTH_MODEL"

    summary = {
        "status": status,
        "pilot_donors": 78,
        "pilot_reference_cells": int(len(cell_meta)),
        "validation_expression_rows_read": 0,
        "full_anchor_mean_UMI": global_full_mean,
        "achieved_U_range": [
            float(depth_audit["achieved_global_U"].min()),
            float(depth_audit["achieved_global_U"].max()),
        ],
        "model_counts": model_counts.to_dict(orient="records"),
        "factor_quality_passed": int(factor_pass.sum()),
        "factor_quality_total": int(len(factor_pass)),
        "excluded_factors": parameters_with_gate.loc[~parameters_with_gate["downstream_eligible"], ["mode", "factor_id"]].to_dict(orient="records"),
        "checks": checks,
        "formulas": {
            "q_moment": "lambda_proj,k(U)=1+theta_ref,k*q_B,k(U)",
            "hierarchical_q": "log(1+q_fold,k(U))=log(1+q_k(U))+eta_fold,k",
            "aspect_ratio": "c=p/(n-b)",
            "BBP": "q_B>sqrt(c)",
            "sample_outlier": "lambda_out=(1+q_B)(1+c/q_B)",
            "theta_R": "(q_B^2-c)/(q_B(q_B+1)) above BBP; 0 otherwise",
        },
    }
    (args.outdir / "STEP4_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (args.outdir / "STEP4_STATUS.txt").write_text(status + "\n")
    report = [
        "# SLE disease application: Step 4 pilot-only depth law",
        "",
        f"**Decision: {status}**",
        "",
        "Only the 78 frozen pilot donors and Step-3 reference rows were expression-accessed; hidden validation expression rows read: 0.",
        "",
        "## Locked estimator",
        "",
        "Cell subsets are nested and expression-blind. UMI matrices are nested binomial thinnings. Every candidate is projected into the frozen Step-3 loading basis; no candidate-specific HVG selection or SVD is performed.",
        "",
        "The fixed-basis moment lambda_proj=1+theta_ref*q_B estimates q_B(U). The RMT sample-outlier equation and BBP threshold are then used only to convert fitted q_B and c=p/(n-b) into recoverability Theta_R.",
        "",
        "## Numerical result",
        "",
        f"- Full pilot anchor: {global_full_mean:.2f} achieved UMI/cell.",
        f"- Evaluated S={list(S_GRID)} and requested U={list(U_GRID)} with {REPEATS} locked repeats.",
        f"- Achieved U range: {summary['achieved_U_range'][0]:.2f}--{summary['achieved_U_range'][1]:.2f} UMI/cell.",
        f"- q-model quality gates passed: {summary['factor_quality_passed']}/{summary['factor_quality_total']} frozen factors.",
        "- Factors failing the locked q-quality gate are excluded before disease MI; no Y label was used for this decision.",
        "- Selected model counts: " + "; ".join(
            f"{row['mode']} {row['selected_model']}={row['factors']}" for row in summary["model_counts"]
        ) + ".",
        "",
        "Disease label Y was not used as a target, disease MI was not computed, optimization was not run, and the hidden validation set remains sealed.",
    ]
    (args.outdir / "STEP4_REPORT.md").write_text("\n".join(report) + "\n")
    (args.outdir / "ACCESS_AUDIT.txt").write_text(
        "scope=78_frozen_pilot_donors_step3_reference_rows_only\n"
        f"pilot_raw_rows_read={len(cell_meta)}\n"
        "validation_raw_rows_read=0\n"
        "disease_label_target_used=FALSE\n"
        "disease_MI_computed=FALSE\n"
        "optimization_run=FALSE\n"
    )
    files = sorted(path for path in args.outdir.iterdir() if path.is_file() and path.name != "CHECKSUMS.sha256")
    with (args.outdir / "CHECKSUMS.sha256").open("w") as handle:
        for path in files:
            handle.write(f"{sha256(path)}  {path.name}\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
