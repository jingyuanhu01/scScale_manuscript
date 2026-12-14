"""Nested disease calibration with training-only preprocessing and RMT providers.

A provider rebuilds coordinates from its training donor indices. Cached
representations must never be generated from the full-pilot labelled basis.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
from sklearn.metrics import roc_auc_score

RIDGES = np.asarray([1e-4, 1e-3, 1e-2, .1, 1., 10., 100.])


def nuisance(frame, mean, sd):
    return np.column_stack([
        np.ones(len(frame)), frame.ancestry.astype(str).eq("Asian"),
        frame.sex.astype(str).eq("male"), (frame.age.to_numpy(float)-mean)/sd,
        *[frame[f"cohort_fraction_{i}"].to_numpy(float) for i in (1, 2, 3)],
    ]).astype(float)


@dataclass
class Transform:
    age_mean: float
    age_sd: float
    hx: np.ndarray
    hy: np.ndarray
    sx: np.ndarray
    sy: float

    def apply(self, h, y, frame):
        c = nuisance(frame, self.age_mean, self.age_sd)
        # Validation labels affect only the evaluation target, never predictors.
        return (h-c@self.hx)/self.sx, (y-c@self.hy)/self.sy


def fit_transform(h, y, frame):
    y = np.asarray(y, float)
    counts = np.bincount(y.astype(int), minlength=2)
    if np.any(counts == 0):
        raise ValueError("training fold must contain both disease groups")
    root = np.sqrt(len(y)/(2*counts[y.astype(int)]))
    mean, sd = float(frame.age.mean()), max(float(frame.age.std(ddof=0)), 1e-12)
    c = nuisance(frame, mean, sd)
    cw = c*root[:, None]
    hx = np.linalg.lstsq(cw, h*root[:, None], rcond=None)[0]
    hy = np.linalg.lstsq(cw, y*root, rcond=None)[0]
    sx = np.sqrt(np.sum(((h-c@hx)*root[:, None])**2, axis=0))
    sy = float(np.linalg.norm((y-c@hy)*root))
    if sy <= 1e-12:
        raise ValueError("zero disease residual variance")
    state = Transform(mean, sd, hx, hy, np.where(sx > 1e-12, sx, 1.), sy)
    x, target = state.apply(h, y, frame)
    return state, x*root[:, None], target*root


def rho(y, prediction):
    if np.std(y) <= 1e-12 or np.std(prediction) <= 1e-12:
        return 0.
    return float(max(np.corrcoef(y, prediction)[0, 1], 0.)**2)


def fit_fold(h, y, frame, train, test, ridge):
    state, x, target = fit_transform(h[train], y[train], frame.iloc[train])
    beta = np.linalg.solve(x.T@x+ridge*np.eye(x.shape[1]), x.T@target)
    xt, yt = state.apply(h[test], y[test], frame.iloc[test])
    # Undo the training-target scale before pooling different validation folds.
    return xt@beta*state.sy, yt*state.sy, beta, state


def choose_ridge(provider, y, frame, folds, allowed):
    prediction = np.full((len(RIDGES), len(y)), np.nan)
    target = np.full(len(y), np.nan)
    for fold in sorted(set(folds[allowed])):
        test = allowed[folds[allowed] == fold]
        train = allowed[folds[allowed] != fold]
        h = provider(train)
        for k, ridge in enumerate(RIDGES):
            prediction[k, test], target[test], _, _ = fit_fold(h, y, frame, train, test, ridge)
    scores = [rho(target[allowed], p[allowed]) for p in prediction]
    best = max(range(len(RIDGES)), key=lambda k: (scores[k], RIDGES[k]))
    return float(RIDGES[best])


def nested_crossfit(provider, y, frame, folds):
    y, folds = np.asarray(y, float), np.asarray(folds, int)
    prediction, target = np.full(len(y), np.nan), np.full(len(y), np.nan)
    audit = []
    for fold in sorted(set(folds)):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        ridge = choose_ridge(provider, y, frame, folds, train)
        prediction[test], target[test], _, _ = fit_fold(provider(train), y, frame, train, test, ridge)
        audit.append({"fold": int(fold), "ridge": ridge,
                      "training_donors": frame.iloc[train].donor_id.astype(str).tolist(),
                      "test_donors": frame.iloc[test].donor_id.astype(str).tolist()})
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise RuntimeError("incomplete nested predictions")
    return {"prediction": prediction, "target": target, "rho_cv": rho(target, prediction),
            "auc": float(roc_auc_score(y, prediction)),
            "final_ridge": choose_ridge(provider, y, frame, folds, np.arange(len(y))),
            "outer_ridges": [r["ridge"] for r in audit], "fold_audit": audit}


def cache_key(train):
    return hashlib.sha256(np.asarray(sorted(train), dtype=np.int64).tobytes()).hexdigest()[:16]


class CachedRepresentation:
    def __init__(self, directory: Path, mode: str, donors):
        self.directory, self.mode = directory, mode
        self.donors = np.asarray(donors).astype(str)

    def __call__(self, train):
        path = self.directory / f"{self.mode}_{cache_key(train)}.npz"
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["donors"], self.donors):
                raise ValueError("fold representation donor order mismatch")
            if not np.array_equal(data["training_indices"], np.sort(train)):
                raise ValueError("fold representation training donor mismatch")
            if str(data["normalization"].item()) != "all_gene_UMI":
                raise ValueError("incompatible fold normalization")
            return data["h"].copy()


def select_target(manifest, scope):
    if scope not in ("all_eligible", "heldout"):
        raise ValueError(f"unknown target scope: {scope}")
    roles = ["pilot", "sealed_validation"] if scope == "all_eligible" else ["sealed_validation"]
    selected = manifest.loc[manifest.role.isin(roles)].copy().sort_values("donor_id").reset_index(drop=True)
    expected = 256 if scope == "all_eligible" else 178
    if len(selected) != expected or selected.donor_id.duplicated().any():
        raise ValueError(f"expected {expected} unique target donors")
    if "eligible_primary" in selected and not selected.eligible_primary.astype(str).str.lower().eq("true").all():
        raise ValueError("ineligible donor in target cohort")
    return selected
