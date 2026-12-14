#!/usr/bin/env python3
"""Step 9: one-time sealed validation for the SLE disease application.

The design, cell order, thinning seeds, endpoints and reporting policy come
from the frozen Step-8 V2 bundle.  No model, threshold or endpoint is tuned on
the 178 sealed donors.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.linalg as la
import scipy.sparse as sp
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from run_sle_step5_disease_mi import MODE_FILES, MODE_LABELS
from run_sle_step6_dual_optimization import ContinuousRIEvaluator


SLE = "systemic lupus erythematosus"
CONTROL = "normal"
M = 178
S_STAR = 1336
U_STAR = 1102.2497867043894
CELL_ORDER_SEED = 20260822
THINNING_SEED = 20260823
BOOTSTRAP_SEED = 20260824
BOOTSTRAPS = 1000
MIN_LOCAL_CELLS = 5
SCALE_FACTOR = 10000.0
CELL_TYPES_S3 = ("B", "NK", "PB", "Progen", "Prolif", "T4", "T8", "cDC", "cM", "ncM", "pDC")
LOCAL_MODES = ("local_T4_naive", "local_CytoT_GZMHplus", "local_cM")
DISPLAY = {
    "global": "Global",
    "local_T4_naive": "Local naive CD4 T",
    "local_CytoT_GZMHplus": "Local GZMH+ CD8 T",
    "local_cM": "Local classical monocyte",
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
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def bh_adjust(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    result = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return result
    order = valid[np.argsort(p[valid])]
    ranked = p[order] * len(order) / np.arange(1, len(order) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    result[order] = np.minimum(ranked, 1.0)
    return result


def nuisance_raw(frame: pd.DataFrame, age_mean: float, age_sd: float) -> tuple[np.ndarray, list[str]]:
    age = (frame["age"].to_numpy(float) - age_mean) / max(age_sd, 1e-12)
    matrix = np.column_stack(
        [
            np.ones(len(frame)),
            (frame["ancestry"].astype(str).to_numpy() == "Asian").astype(float),
            (frame["sex"].astype(str).to_numpy() == "male").astype(float),
            age,
            frame["cohort_fraction_1"].to_numpy(float),
            frame["cohort_fraction_2"].to_numpy(float),
            frame["cohort_fraction_3"].to_numpy(float),
        ]
    )
    names = ["intercept", "Asian", "male", "age_z", "cohort_fraction_1", "cohort_fraction_2", "cohort_fraction_3"]
    return matrix, names


def independent_columns(matrix: np.ndarray) -> np.ndarray:
    keep: list[int] = []
    current = np.empty((len(matrix), 0))
    for j in range(matrix.shape[1]):
        trial = np.column_stack([current, matrix[:, j]])
        if np.linalg.matrix_rank(trial) > np.linalg.matrix_rank(current):
            keep.append(j)
            current = trial
    return np.asarray(keep, int)


def group_weights(frame: pd.DataFrame) -> np.ndarray:
    disease = frame["disease"].astype(str).to_numpy()
    n_case = max(int(np.sum(disease == SLE)), 1)
    n_control = max(int(np.sum(disease == CONTROL)), 1)
    w = np.where(disease == SLE, 0.5 / n_case, 0.5 / n_control)
    return w * len(frame) / w.sum()


def weighted_partial_rho(score: np.ndarray, frame: pd.DataFrame, nuisance: np.ndarray) -> float:
    y = (frame["disease"].astype(str).to_numpy() == SLE).astype(float)
    w = group_weights(frame)
    root = np.sqrt(w)
    cw = root[:, None] * nuisance
    q, _ = np.linalg.qr(cw, mode="reduced")
    sr = root * score - q @ (q.T @ (root * score))
    yr = root * y - q @ (q.T @ (root * y))
    denominator = float(np.linalg.norm(sr) * np.linalg.norm(yr))
    if denominator <= 1e-12:
        return 0.0
    correlation = float(sr @ yr / denominator)
    return max(correlation, 0.0) ** 2


def information_from_rho(rho: float) -> float:
    return -0.5 * math.log1p(-min(max(float(rho), 0.0), 1.0 - 1e-12))


def project_mean(
    counts: sp.csr_matrix,
    library: np.ndarray,
    feature_positions: np.ndarray,
    mean: np.ndarray,
    sd: np.ndarray,
    loadings: np.ndarray,
) -> np.ndarray:
    selected = counts[:, feature_positions].astype(np.float32, copy=True)
    selected = selected.multiply((SCALE_FACTOR / library)[:, None]).tocsr()
    np.log1p(selected.data, out=selected.data)
    feature_mean = np.asarray(selected.mean(axis=0)).ravel().astype(float)
    return ((feature_mean - mean) / sd) @ loadings


def thin_union(
    union_counts: sp.csr_matrix,
    full_library: np.ndarray,
    p: float,
    seed: int,
) -> tuple[sp.csr_matrix, np.ndarray]:
    if p >= 1.0 - 1e-15:
        return union_counts.copy(), full_library.astype(float, copy=True)
    rng = np.random.default_rng(seed)
    result = union_counts.copy()
    result.data = rng.binomial(result.data.astype(np.int64), p).astype(np.float32)
    result.eliminate_zeros()
    union_full = np.asarray(union_counts.sum(axis=1)).ravel().astype(np.int64)
    other = np.maximum(np.rint(full_library).astype(np.int64) - union_full, 0)
    other_thinned = rng.binomial(other, p)
    library = np.asarray(result.sum(axis=1)).ravel().astype(float) + other_thinned
    if np.any(library <= 0):
        raise RuntimeError("zero-library cell after thinning")
    return result.tocsr(), library


def pseudobulk_logcpm(counts: sp.csr_matrix, library: np.ndarray, mask: np.ndarray, gene_pos: np.ndarray) -> np.ndarray:
    if int(mask.sum()) == 0:
        return np.full(len(gene_pos), np.nan)
    total = float(library[mask].sum())
    gene = np.asarray(counts[mask][:, gene_pos].sum(axis=0)).ravel().astype(float)
    return np.log1p(1e6 * gene / max(total, 1.0))


def meta_wls_effect(values: np.ndarray, weights: np.ndarray, frame: pd.DataFrame) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    strata = []
    for ancestry in ("Asian", "European American"):
        use = (frame["ancestry"].astype(str).to_numpy() == ancestry) & np.isfinite(values) & np.isfinite(weights) & (weights > 0)
        sub = frame.loc[use].reset_index(drop=True)
        y = values[use]
        w = weights[use]
        if len(sub) < 12 or sub["disease"].nunique() < 2:
            rows.append({"stratum": ancestry, "estimate": np.nan, "se": np.nan, "p": np.nan, "n": len(sub)})
            continue
        age = sub["age"].to_numpy(float)
        age = (age - age.mean()) / max(float(age.std()), 1e-12)
        x = np.column_stack(
            [
                np.ones(len(sub)),
                (sub["disease"].astype(str).to_numpy() == SLE).astype(float),
                (sub["sex"].astype(str).to_numpy() == "male").astype(float),
                age,
                sub["cohort_fraction_1"].to_numpy(float),
                sub["cohort_fraction_2"].to_numpy(float),
                sub["cohort_fraction_3"].to_numpy(float),
            ]
        )
        keep = independent_columns(x)
        if 1 not in keep:
            raise RuntimeError("disease column aliased in WLS")
        disease_position = int(np.flatnonzero(keep == 1)[0])
        x = x[:, keep]
        root = np.sqrt(w / np.mean(w))
        xw = root[:, None] * x
        yw = root * y
        bread = np.linalg.pinv(xw.T @ xw)
        beta = bread @ (xw.T @ yw)
        resid = yw - xw @ beta
        hat = np.sum((xw @ bread) * xw, axis=1)
        adj = resid / np.maximum(1.0 - hat, 1e-6)
        meat = xw.T @ ((adj * adj)[:, None] * xw)
        covariance = bread @ meat @ bread
        effect = float(beta[disease_position])
        se = math.sqrt(max(float(covariance[disease_position, disease_position]), 0.0))
        p = float(2 * norm.sf(abs(effect / se))) if se > 0 else np.nan
        row = {"stratum": ancestry, "estimate": effect, "se": se, "p": p, "n": len(sub)}
        rows.append(row)
        if np.isfinite(se) and se > 0:
            strata.append((effect, se))
    if strata:
        inv = np.asarray([1 / (se * se) for _, se in strata])
        effects = np.asarray([effect for effect, _ in strata])
        estimate = float(np.sum(inv * effects) / np.sum(inv))
        se = float(math.sqrt(1 / np.sum(inv)))
        p = float(2 * norm.sf(abs(estimate / se)))
    else:
        estimate = se = p = np.nan
    rows.append({"stratum": "meta_IVW", "estimate": estimate, "se": se, "p": p, "n": int(np.isfinite(values).sum())})
    return rows


def sle_correlation(x: np.ndarray, y: np.ndarray, frame: pd.DataFrame) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    pieces = []
    for ancestry in ("Asian", "European American"):
        use = (
            (frame["disease"].astype(str).to_numpy() == SLE)
            & (frame["ancestry"].astype(str).to_numpy() == ancestry)
            & np.isfinite(x) & np.isfinite(y)
        )
        n = int(use.sum())
        r = float(np.corrcoef(x[use], y[use])[0, 1]) if n >= 4 and np.std(x[use]) > 0 and np.std(y[use]) > 0 else np.nan
        rows.append({"stratum": ancestry, "estimate": r, "se": 1 / math.sqrt(n - 3) if n > 3 else np.nan, "p": np.nan, "n": n})
        if np.isfinite(r) and n > 3:
            pieces.append((np.arctanh(np.clip(r, -0.999999, 0.999999)), n - 3))
    if pieces:
        z = float(sum(v * w for v, w in pieces) / sum(w for _, w in pieces))
        rmeta = float(np.tanh(z))
        se = float(1 / math.sqrt(sum(w for _, w in pieces)))
    else:
        rmeta = se = np.nan
    rows.append({"stratum": "meta_FisherZ", "estimate": rmeta, "se": se, "p": np.nan, "n": int(sum(row["n"] for row in rows))})
    return rows
