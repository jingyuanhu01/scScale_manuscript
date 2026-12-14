"""Frozen-model and dataset helpers for SLE Step 9."""

from __future__ import annotations

import math
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.linalg as la

from run_sle_step5_disease_mi import MODE_FILES
from run_sle_step9_one_time_validation import (
    MIN_LOCAL_CELLS, SCALE_FACTOR, group_weights, independent_columns,
    nuisance_raw, pseudobulk_logcpm, log,
)


def reconstruct_pilot_models(manifest: pd.DataFrame, step5_dir: Path):
    pilot = manifest.loc[manifest["role"] == "pilot"].copy().sort_values("donor_id").reset_index(drop=True)
    support = pd.read_csv(step5_dir / "PILOT_DONOR_CELL_SUPPORT.csv", dtype={"donor_id": str})
    summaries = pd.read_csv(step5_dir / "PILOT_DONOR_FACTOR_SUMMARIES.csv", dtype={"donor_id": str, "factor_id": str})
    pilot = pilot.merge(support, on="donor_id", how="left", validate="one_to_one")
    age_mean = float(pilot["age"].mean())
    age_sd = float(pilot["age"].std(ddof=0))
    c_all, names = nuisance_raw(pilot, age_mean, age_sd)
    keep = independent_columns(c_all)
    c = c_all[:, keep]
    names = [names[j] for j in keep]
    root = np.sqrt(group_weights(pilot))
    cw = root[:, None] * c
    models = {}
    for mode in MODE_FILES:
        payload = np.load(step5_dir / f"DISEASE_MI_CONTRACT_{mode.upper()}.npz", allow_pickle=True)
        coordinate_ids = payload["coordinate_ids"].astype(str)
        factor_ids = coordinate_ids if mode == "global" else coordinate_ids[1:]
        frame = summaries.loc[summaries["mode"] == mode]
        means = frame.pivot(index="donor_id", columns="factor_id", values="full_depth_mean_score").reindex(index=pilot["donor_id"], columns=factor_ids).to_numpy(float)
        within = frame.pivot(index="donor_id", columns="factor_id", values="within_cell_variance").reindex(index=pilot["donor_id"], columns=factor_ids).to_numpy(float)
        counts = frame.pivot(index="donor_id", columns="factor_id", values="cells").reindex(index=pilot["donor_id"], columns=factor_ids).to_numpy(float)[:, 0]
        between = payload["factor_between_variance"].astype(float)
        typical_within = payload["factor_within_variance"].astype(float)
        center = means.mean(axis=0)
        reliability = between[None, :] / (between[None, :] + within / np.maximum(counts[:, None], 1))
        shrunken = center[None, :] + reliability * (means - center[None, :])
        h = shrunken if mode == "global" else np.column_stack([pilot[f"fraction_{mode}"].to_numpy(float), shrunken])
        hw = root[:, None] * h
        nuisance_beta = np.linalg.lstsq(cw, hw, rcond=None)[0]
        residual = hw - cw @ nuisance_beta
        scale = np.sqrt(np.sum(residual * residual, axis=0))
        g = payload["g_shrunk"].astype(float)
        covariance = payload["G"].astype(float)
        ridge = float(payload["ridge"][0])
        beta = la.solve(covariance + ridge * np.eye(len(g)), g, assume_a="pos", check_finite=False)
        models[mode] = {
            "factor_ids": factor_ids, "between": between,
            "typical_within": typical_within, "factor_center": center,
            "nuisance_beta": nuisance_beta, "scale": scale, "beta": beta,
            "ridge": ridge,
            "shrinkage": float(np.linalg.norm(g)/max(np.linalg.norm(payload["g_raw"]), 1e-15)),
        }
    return models, age_mean, age_sd, keep, names


def disease_coordinates(mode, factor_mean, factor_cells, abundance, model):
    center = np.asarray(model["factor_center"], float)
    between = np.asarray(model["between"], float)
    within = np.asarray(model["typical_within"], float)
    cells = np.asarray(factor_cells, float)
    reliability = between[None, :] / (between[None, :] + within[None, :] / np.maximum(cells[:, None], 1))
    if mode != "global":
        reliability[cells < MIN_LOCAL_CELLS, :] = 0.0
    safe_mean = np.where(np.isfinite(factor_mean), factor_mean, center[None, :])
    shrunken = center[None, :] + reliability * (safe_mean - center[None, :])
    h = shrunken if mode == "global" else np.column_stack([abundance, shrunken])
    return h


def fixed_disease_score(mode, factor_mean, factor_cells, abundance, nuisance, model):
    h = disease_coordinates(mode, factor_mean, factor_cells, abundance, model)
    residual = h - nuisance @ np.asarray(model["nuisance_beta"], float)
    return (residual / np.asarray(model["scale"], float)) @ np.asarray(model["beta"], float)


def multivariate_plugin_rho(h, frame, model):
    """Retrospective covariance plug-in analogue of the regularized RMT proxy.

    Uses the same g'(G+lambda I)^-1 g, pilot-frozen lambda and shrinkage.
    Empirical covariances are estimated within each dataset, NOT an independent
    prediction test. Finite-sample plug-in bias is not removed by bootstrapping.
    """
    from sle_pilot_crossfit import fit_transform
    y = frame.disease.astype(str).eq("systemic lupus erythematosus").to_numpy(float)
    _, x, target = fit_transform(h, y, frame)
    g = (x.T@target)*model["shrinkage"]
    value = float(g@np.linalg.solve(x.T@x+model["ridge"]*np.eye(x.shape[1]), g))
    return float(np.clip(value, 0., 1.-1e-12))


def dataset_specs(contract: pd.DataFrame, neighborhood: pd.DataFrame, s_star: int, u_star: float):
    specs = []
    for row in contract.itertuples(index=False):
        specs.append({"dataset_id": row.dataset_id, "role": row.role,
                      "S": None if pd.isna(row.S_nominal) else int(row.S_nominal),
                      "U": None if pd.isna(row.U_nominal) else float(row.U_nominal)})
    for row in neighborhood.itertuples(index=False):
        s, u = int(row.S), float(row.U)
        if s == s_star and np.isclose(u, u_star):
            continue
        specs.append({"dataset_id": f"N_S{s}_U{u:.3f}", "role": "sealed_surface_calibration", "S": s, "U": u})
    if len({x["dataset_id"] for x in specs}) != len(specs):
        raise RuntimeError("duplicate dataset specification")
    return specs


def process_pilot_module_reference(adata: ad.AnnData, obs: pd.DataFrame, pilot: pd.DataFrame, gene_index: np.ndarray):
    primary = dict(zip(pilot["donor_id"].astype(str), pilot["primary_state"].astype(str)))
    values = []
    for number, donor in enumerate(pilot["donor_id"].astype(str), start=1):
        donor_obs = obs.loc[(obs["donor_id"] == donor) & (obs["disease_state"].astype(str) == primary[donor])]
        rows = donor_obs["raw_row"].to_numpy(np.int64)
        raw = adata.raw.X[rows, :].tocsr()
        library = np.asarray(raw.sum(axis=1)).ravel().astype(float)
        counts = raw[:, gene_index].tocsr()
        mask = donor_obs["author_cell_type"].astype(str).to_numpy() == "cM"
        values.append(pseudobulk_logcpm(counts, library, mask, np.arange(len(gene_index))))
        del raw, counts
        if number % 20 == 0 or number == len(pilot):
            log(f"pilot module reference: {number}/{len(pilot)} donors")
    matrix = np.vstack(values)
    mean = np.nanmean(matrix, axis=0)
    sd = np.nanstd(matrix, axis=0, ddof=1)
    sd[~np.isfinite(sd) | (sd <= 1e-8)] = 1.0
    return mean, sd
