#!/usr/bin/env python3
"""Step 3: freeze pilot-only RNA preprocessing and Global/Local RMT bases.

The raw matrix is sliced only at donor rows already assigned to the frozen
pilot. Validation expression is never read. This step does not fit q(S,U),
compute disease MI, optimize a design, or evaluate hidden biological results.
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
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score


SEED = 20260820
SLE = "systemic lupus erythematosus"
CONTROL = "normal"
SCALE_FACTOR = 10000.0
DETECTION_FRACTION = 0.01
DETECTION_DONOR_FRACTION = 0.20
MIN_LOCAL_SCORE_CELLS = 20
FEATURE_FOLDS = 5
FEATURE_MEDIAN_RETENTION_GATE = 0.85
FEATURE_MIN_RETENTION_GATE = 0.75
GLOBAL_P_CANDIDATES = (500, 750, 1000, 1500, 2000)
LOCAL_P_CANDIDATES = (250, 500, 750, 1000)
GLOBAL_REFERENCE_CELLS_PER_DONOR = 450
LOCAL_REFERENCE_MAX_PER_DONOR = 300
LOCAL_REFERENCE_QUANTILE = 0.05
MP_BULK_LOG_MAE_GATE = 0.25
FACTOR_SUBSPACE_MEDIAN_GATE = 0.80
FACTOR_FOLD_COVERAGE_GATE = 0.80
ANNOTATION_TARGET_F1_GATES = {
    "cM": 0.80,
    "T4_naive": 0.80,
    "CytoT_GZMH+": 0.75,
}
MODES = {
    "global": (None, None),
    "local_T4_naive": ("ct_cov", "T4_naive"),
    "local_CytoT_GZMHplus": ("ct_cov", "CytoT_GZMH+"),
    "local_cM": ("author_cell_type", "cM"),
}


def log(message: str) -> None:
    print(message, flush=True)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def stable_hash(text: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big"
    )


def log_normalize(counts: sp.csr_matrix) -> sp.csr_matrix:
    libs = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    if np.any(libs <= 0):
        raise RuntimeError("zero-library cell in pilot reference")
    result = counts.astype(np.float32, copy=True)
    result = result.multiply((SCALE_FACTOR / libs)[:, None]).tocsr()
    np.log1p(result.data, out=result.data)
    result.eliminate_zeros()
    return result


def sparse_gene_stats(normalized: sp.csr_matrix) -> tuple[np.ndarray, ...]:
    n = normalized.shape[0]
    mean = np.asarray(normalized.mean(axis=0)).ravel().astype(np.float64)
    squared = normalized.copy()
    np.square(squared.data, out=squared.data)
    second = np.asarray(squared.mean(axis=0)).ravel().astype(np.float64)
    variance = np.maximum(second - mean * mean, 0.0)
    detected = np.bincount(normalized.indices, minlength=normalized.shape[1]) / n
    return mean, variance, detected


def mean_bin_score(mean: np.ndarray, variance: np.ndarray, bins: int = 20) -> np.ndarray:
    order = np.argsort(mean, kind="stable")
    bin_id = np.empty(len(mean), dtype=np.int32)
    bin_id[order] = np.minimum(bins - 1, np.arange(len(mean)) * bins // len(mean))
    value = np.log1p(variance)
    score = np.zeros(len(mean), dtype=np.float64)
    for b in range(bins):
        idx = np.flatnonzero(bin_id == b)
        center = float(np.median(value[idx]))
        mad = float(np.median(np.abs(value[idx] - center))) * 1.4826
        if not np.isfinite(mad) or mad <= 1e-12:
            mad = float(np.std(value[idx]))
        if not np.isfinite(mad) or mad <= 1e-12:
            mad = 1.0
        score[idx] = (value[idx] - center) / mad
    return score.astype(np.float32)


def make_donor_folds(manifest: pd.DataFrame) -> dict[str, int]:
    assignment: dict[str, int] = {}
    for _, group in manifest.groupby(["disease", "ancestry"], observed=True):
        donor_ids = sorted(
            group["donor_id"].astype(str),
            key=lambda x: (stable_hash(f"step3-fold|{x}"), x),
        )
        for position, donor in enumerate(donor_ids):
            assignment[donor] = position % FEATURE_FOLDS
    return assignment


def top_features(score: np.ndarray, eligible: np.ndarray, names: np.ndarray, p: int) -> np.ndarray:
    idx = np.flatnonzero(eligible & np.isfinite(score))
    if len(idx) < p:
        raise RuntimeError(f"only {len(idx)} eligible genes for requested p={p}")
    order = sorted(idx, key=lambda i: (-float(score[i]), str(names[i])))
    return np.asarray(order[:p], dtype=np.int64)


def freeze_features(
    mode: str,
    scores: np.ndarray,
    detection: np.ndarray,
    donor_ids: list[str],
    folds: dict[str, int],
    gene_names: np.ndarray,
    technical: np.ndarray,
    candidates: tuple[int, ...],
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    valid_donor = np.any(np.isfinite(scores), axis=1)
    n_valid = int(valid_donor.sum())
    minimum_donors = max(4, int(math.ceil(DETECTION_DONOR_FRACTION * n_valid)))
    eligible = (
        ~technical
        & (np.sum((detection >= DETECTION_FRACTION) & np.isfinite(detection), axis=0) >= minimum_donors)
    )
    full_score = np.nanmedian(scores[valid_donor], axis=0)
    rows = []
    passing = []
    for p in candidates:
        if int(eligible.sum()) < p:
            continue
        full_set = set(top_features(full_score, eligible, gene_names, p).tolist())
        retention = []
        for fold in range(FEATURE_FOLDS):
            keep = np.asarray(
                [valid_donor[i] and folds[donor_ids[i]] != fold for i in range(len(donor_ids))]
            )
            fold_score = np.nanmedian(scores[keep], axis=0)
            fold_set = set(top_features(fold_score, eligible, gene_names, p).tolist())
            retention.append(len(full_set & fold_set) / p)
        median_retention = float(np.median(retention))
        minimum_retention = float(np.min(retention))
        passed = (
            median_retention >= FEATURE_MEDIAN_RETENTION_GATE
            and minimum_retention >= FEATURE_MIN_RETENTION_GATE
        )
        passing.append(p) if passed else None
        rows.append(
            {
                "mode": mode,
                "p_candidate": p,
                "eligible_genes": int(eligible.sum()),
                "scoring_donors": n_valid,
                "minimum_detection_donors": minimum_donors,
                "median_fold_retention": median_retention,
                "minimum_fold_retention": minimum_retention,
                "pass": passed,
            }
        )
    if not passing:
        raise RuntimeError(f"{mode}: no feature-count candidate passed frozen stability gates")
    selected_p = max(passing)
    selected = top_features(full_score, eligible, gene_names, selected_p)
    return selected, pd.DataFrame(rows), eligible


def mp_quantiles(c: float, probabilities: np.ndarray) -> np.ndarray:
    if not np.isfinite(c) or c <= 0:
        raise ValueError("invalid MP aspect ratio")
    theta = np.linspace(1e-6, np.pi - 1e-6, 100001)
    root = math.sqrt(c)
    x = 1 + c - 2 * root * np.cos(theta)
    lo = (1 - root) ** 2
    hi = (1 + root) ** 2
    density = np.sqrt(np.maximum((hi - x) * (x - lo), 0)) / np.maximum(
        2 * np.pi * c * x, 1e-300
    )
    weight = density * 2 * root * np.sin(theta)
    increment = 0.5 * (weight[:-1] + weight[1:]) * np.diff(theta)
    cdf = np.concatenate([[0.0], np.cumsum(increment)])
    cdf /= cdf[-1]
    return np.interp(probabilities, cdf, x)


def protected_batch_basis(metadata: pd.DataFrame) -> dict[str, np.ndarray | int | list[str]]:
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
    levels = [1, 2, 3, 4]
    batch = np.column_stack(
        [
            (metadata["Processing_Cohort"].to_numpy(int) == level).astype(float)
            for level in levels
        ]
    )
    beta = np.linalg.pinv(protected) @ batch
    batch_perp = batch - protected @ beta
    q, r, piv = la.qr(batch_perp, mode="economic", pivoting=True, check_finite=False)
    diag = np.abs(np.diag(r))
    rank = int(np.sum(diag > (diag.max() if len(diag) else 0) * 1e-10))
    q = q[:, :rank] if rank else np.zeros((n, 0), dtype=float)
    return {
        "q": q,
        "rank": rank,
        "batch_perp": batch_perp,
        "batch_levels": levels,
        "protected_rank": int(np.linalg.matrix_rank(protected)),
        "batch_pivots": piv[:rank].astype(int),
    }


def fit_spectrum(
    transformed: np.ndarray, metadata: pd.DataFrame, mode: str
) -> dict[str, object]:
    x = transformed - transformed.mean(axis=0, keepdims=True)
    batch = protected_batch_basis(metadata)
    q_batch = batch["q"]
    corrected = x - q_batch @ (q_batch.T @ x) if batch["rank"] else x.copy()
    n_effective = len(x) - int(batch["rank"])
    covariance = np.asarray(corrected.T @ corrected, dtype=np.float64) / n_effective
    eigenvalues, eigenvectors = la.eigh(
        covariance, overwrite_a=True, check_finite=False, driver="evd"
    )
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]
    p = transformed.shape[1]
    c = p / n_effective
    probabilities = np.asarray([0.10, 0.20, 0.30, 0.40, 0.50])
    mp_q = mp_quantiles(c, probabilities)
    tau2 = float(np.median(eigenvalues) / mp_q[-1])
    normalized = eigenvalues / tau2
    edge = (1 + math.sqrt(c)) ** 2
    center = normalized - 1 - c
    discriminant = center * center - 4 * c
    q_hat = np.full_like(normalized, np.nan)
    valid = discriminant > 0
    q_hat[valid] = 0.5 * (center[valid] + np.sqrt(discriminant[valid]))
    active = valid & (normalized > edge * (1 + 1e-10)) & (q_hat > math.sqrt(c))
    theta = np.zeros_like(normalized)
    theta[active] = (q_hat[active] ** 2 - c) / (
        q_hat[active] * (q_hat[active] + 1)
    )
    empirical_q = np.quantile(normalized, probabilities, method="median_unbiased")
    bulk_log_mae = float(np.mean(np.abs(np.log(empirical_q) - np.log(mp_q))))
    active_index = np.flatnonzero(active)
    loadings = eigenvectors[:, active_index]
    # Deterministic sign convention.
    for j in range(loadings.shape[1]):
        anchor = int(np.argmax(np.abs(loadings[:, j])))
        if loadings[anchor, j] < 0:
            loadings[:, j] *= -1
    uncorrected_scores = x @ loadings
    corrected_scores = corrected @ loadings
    denominator = np.sum(uncorrected_scores * uncorrected_scores, axis=0)
    h_batch = np.divide(
        np.sum(corrected_scores * corrected_scores, axis=0),
        denominator,
        out=np.ones(loadings.shape[1]),
        where=denominator > 1e-12,
    )
    h_batch = np.clip(h_batch, 0, 1)
    batch_perp = batch["batch_perp"]
    beta_batch = np.linalg.pinv(batch_perp) @ uncorrected_scores
    return {
        "mode": mode,
        "eigenvalues": eigenvalues,
        "normalized": normalized,
        "q_hat_all": q_hat,
        "theta_all": theta,
        "active": active,
        "active_index": active_index,
        "loadings": loadings,
        "h_batch": h_batch,
        "c": c,
        "tau2": tau2,
        "edge": edge,
        "bulk_log_mae": bulk_log_mae,
        "batch_rank": int(batch["rank"]),
        "protected_rank": int(batch["protected_rank"]),
        "n_effective": n_effective,
        "beta_batch_active": beta_batch,
    }


def factor_stability(
    transformed: np.ndarray,
    metadata: pd.DataFrame,
    full: dict[str, object],
    donor_folds: dict[str, int],
    mode: str,
) -> pd.DataFrame:
    full_v = np.asarray(full["loadings"])
    n_full = full_v.shape[1]
    matched = np.zeros((n_full, FEATURE_FOLDS), dtype=float)
    projected = np.zeros((n_full, FEATURE_FOLDS), dtype=float)
    covered = np.zeros((n_full, FEATURE_FOLDS), dtype=float)
    donor = metadata["donor_id"].astype(str).to_numpy()
    for fold in range(FEATURE_FOLDS):
        log(f"{mode}: donor-blocked factor stability fold {fold + 1}/{FEATURE_FOLDS}")
        keep = np.asarray([donor_folds[x] != fold for x in donor])
        fold_fit = fit_spectrum(transformed[keep], metadata.loc[keep].reset_index(drop=True), mode)
        fold_v = np.asarray(fold_fit["loadings"])
        if fold_v.shape[1] == 0 or n_full == 0:
            continue
        similarity = np.abs(full_v.T @ fold_v)
        rows, cols = linear_sum_assignment(-similarity)
        matched[rows, fold] = similarity[rows, cols]
        covered[rows, fold] = 1.0
        projected[:, fold] = np.minimum(
            1.0, np.sqrt(np.sum((full_v.T @ fold_v) ** 2, axis=1))
        )
        del fold_fit, fold_v, similarity
        gc.collect()
    rows = []
    active_indices = np.asarray(full["active_index"], dtype=int)
    for j, spectral_index in enumerate(active_indices):
        rows.append(
            {
                "mode": mode,
                "active_order": j + 1,
                "spectral_rank": int(spectral_index + 1),
                "sample_eigenvalue": float(full["eigenvalues"][spectral_index]),
                "normalized_outlier": float(full["normalized"][spectral_index]),
                "q_reference": float(full["q_hat_all"][spectral_index]),
                "theta_R_reference": float(full["theta_all"][spectral_index]),
                "h_batch_reference": float(full["h_batch"][j]),
                "fold_match_fraction": float(np.mean(covered[j])),
                "median_one_to_one_cosine": float(np.median(matched[j])),
                "median_active_subspace_overlap": float(np.median(projected[j])),
                "minimum_active_subspace_overlap": float(np.min(projected[j])),
            }
        )
    table = pd.DataFrame(rows)
    table["retained_reference_factor"] = (
        (table["fold_match_fraction"] >= FACTOR_FOLD_COVERAGE_GATE)
        & (table["median_active_subspace_overlap"] >= FACTOR_SUBSPACE_MEDIAN_GATE)
    )
    prefix = "G" if mode == "global" else {
        "local_T4_naive": "L_T4N",
        "local_CytoT_GZMHplus": "L_GZMH",
        "local_cM": "L_cM",
    }[mode]
    table["factor_id"] = ""
    retained = table.index[table["retained_reference_factor"]]
    for number, index in enumerate(retained, start=1):
        table.loc[index, "factor_id"] = f"{prefix}{number:02d}"
    return table


def balanced_reference_rows(
    pilot_obs: pd.DataFrame, mode: str, column: str | None, label: str | None
) -> tuple[np.ndarray, int, list[str]]:
    frame = pilot_obs if column is None else pilot_obs.loc[pilot_obs[column].astype(str) == label]
    counts = frame.groupby("donor_id", observed=True).size()
    if mode == "global":
        per_donor = GLOBAL_REFERENCE_CELLS_PER_DONOR
    else:
        per_donor = min(
            LOCAL_REFERENCE_MAX_PER_DONOR,
            int(math.floor(float(counts.quantile(LOCAL_REFERENCE_QUANTILE)))),
        )
    eligible_donors = sorted(counts.index[counts >= per_donor].astype(str))
    selected = []
    for donor in eligible_donors:
        group = frame.loc[frame["donor_id"].astype(str) == donor]
        order = sorted(
            group["_raw_row"].astype(int),
            key=lambda row: (
                stable_hash(f"step3-reference|{mode}|{donor}|raw-row-{row}"),
                row,
            ),
        )
        selected.extend(order[:per_donor])
    return np.asarray(sorted(selected), dtype=np.int64), per_donor, eligible_donors


def mode_reference_matrix(
    raw_x,
    obs: pd.DataFrame,
    rows: np.ndarray,
    feature_indices: np.ndarray,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]:
    # Match Step 4/5/9: all-gene UMI, not selected-feature UMI.
    counts = raw_x[rows, :].tocsr()
    normalized = log_normalize(counts)[:, feature_indices].tocsr()
    dense = normalized.toarray().astype(np.float32, copy=False)
    mean = dense.mean(axis=0, dtype=np.float64)
    sd = dense.std(axis=0, ddof=1, dtype=np.float64)
    if np.any(~np.isfinite(mean)) or np.any(~np.isfinite(sd)) or np.any(sd <= 1e-12):
        raise RuntimeError("invalid frozen feature moments")
    transformed = ((dense - mean) / sd).astype(np.float32)
    metadata = obs.iloc[rows][
        ["donor_id", "disease", "ancestry", "sex", "age", "Processing_Cohort"]
    ].reset_index(drop=True)
    return transformed, metadata, mean, sd


def donor_equal_centroids(scores: np.ndarray, labels: np.ndarray, donors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    classes = np.asarray(sorted(set(map(str, labels))))
    centroids = []
    for cls in classes:
        donor_centroids = []
        for donor in sorted(set(map(str, donors[labels.astype(str) == cls]))):
            index = (labels.astype(str) == cls) & (donors.astype(str) == donor)
            donor_centroids.append(scores[index].mean(axis=0))
        centroids.append(np.mean(donor_centroids, axis=0))
    return classes, np.vstack(centroids)


def predict_centroid(scores: np.ndarray, classes: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    score_norm = scores / np.maximum(np.linalg.norm(scores, axis=1, keepdims=True), 1e-12)
    center_norm = centroids / np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
    return classes[np.argmax(score_norm @ center_norm.T, axis=1)]


def annotation_cv(
    scores: np.ndarray,
    labels: np.ndarray,
    donors: np.ndarray,
    donor_folds: dict[str, int],
    task: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    keep = pd.notna(labels) & (labels.astype(str) != "nan")
    scores = scores[keep]
    labels = labels[keep].astype(str)
    donors = donors[keep].astype(str)
    predictions = {"nearest_centroid": np.empty(len(labels), dtype=object), "logistic": np.empty(len(labels), dtype=object)}
    for fold in range(FEATURE_FOLDS):
        test = np.asarray([donor_folds[d] == fold for d in donors])
        train = ~test
        classes, centroids = donor_equal_centroids(scores[train], labels[train], donors[train])
        predictions["nearest_centroid"][test] = predict_centroid(scores[test], classes, centroids)
        # Deterministic, donor/class-capped training avoids abundant donors dominating.
        train_pick = []
        for donor in sorted(set(donors[train])):
            for cls in sorted(set(labels[train & (donors == donor)])):
                idx = np.flatnonzero(train & (donors == donor) & (labels == cls))
                idx = sorted(idx, key=lambda i: (stable_hash(f"annotation|{task}|{fold}|{donor}|{cls}|{i}"), i))
                train_pick.extend(idx[:500])
        model = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=500,
            solver="lbfgs",
            random_state=SEED,
        )
        model.fit(scores[np.asarray(train_pick, dtype=int)], labels[np.asarray(train_pick, dtype=int)])
        predictions["logistic"][test] = model.predict(scores[test])
    metric_rows = []
    for method, prediction in predictions.items():
        classes = sorted(set(labels))
        per_class = f1_score(labels, prediction, labels=classes, average=None, zero_division=0)
        metric_rows.append(
            {
                "task": task,
                "method": method,
                "balanced_accuracy": balanced_accuracy_score(labels, prediction),
                "macro_F1": f1_score(labels, prediction, average="macro", zero_division=0),
                **{f"F1_{cls}": float(value) for cls, value in zip(classes, per_class)},
            }
        )
    metrics = pd.DataFrame(metric_rows)
    target_columns = [c for c in metrics.columns if c in {f"F1_{x}" for x in ANNOTATION_TARGET_F1_GATES}]
    metrics["target_min_F1"] = metrics[target_columns].min(axis=1) if target_columns else metrics["macro_F1"]
    chosen_row = metrics.sort_values(["target_min_F1", "macro_F1", "method"], ascending=[False, False, True]).iloc[0]
    chosen = str(chosen_row["method"])
    classes, centroids = donor_equal_centroids(scores, labels, donors)
    final: dict[str, object] = {"method": chosen, "classes": classes, "centroids": centroids}
    if chosen == "logistic":
        picks = []
        for donor in sorted(set(donors)):
            for cls in sorted(set(labels[donors == donor])):
                idx = np.flatnonzero((donors == donor) & (labels == cls))
                idx = sorted(idx, key=lambda i: (stable_hash(f"annotation-final|{task}|{donor}|{cls}|{i}"), i))
                picks.extend(idx[:500])
        model = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=500,
            solver="lbfgs",
            random_state=SEED,
        )
        model.fit(scores[np.asarray(picks, dtype=int)], labels[np.asarray(picks, dtype=int)])
        final.update(
            {
                "classes": model.classes_,
                "coef": model.coef_,
                "intercept": model.intercept_,
                "centroids": np.empty((0, scores.shape[1])),
            }
        )
    metrics["selected"] = metrics["method"] == chosen
    return metrics, final


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--reference-only", action="store_true",
                        help="Retain published cell labels; omit the unused annotator audit")
    args = parser.parse_args()
    if args.outdir.exists() and any(args.outdir.iterdir()):
        raise RuntimeError("immutable Step 3 output directory is not empty")
    args.outdir.mkdir(parents=True, exist_ok=True)

    expected_manifest_sha = "e2f8c4c8b6680a8858d485ffa76e06a0f1556e8c2a646d56d156f62042eefc58"
    if sha256_file(args.manifest) != expected_manifest_sha:
        raise RuntimeError("frozen Step 2 manifest SHA-256 mismatch")

    protocol = {
        "version": "SLE_STEP3_RMT_REFERENCE_V2_ALL_GENE_NORMALIZATION",
        "seed": SEED,
        "scope": "78 frozen pilot donors, primary-state cells only",
        "validation_expression_rows_permitted": 0,
        "normalization": "log1p(10000 * raw_count / raw_cell_UMI)",
        "feature_selection": {
            "unsupervised": True,
            "technical_exclusion": "MT-, RPL, RPS",
            "detection_fraction": DETECTION_FRACTION,
            "detection_donor_fraction": DETECTION_DONOR_FRACTION,
            "folds": FEATURE_FOLDS,
            "median_retention_gate": FEATURE_MEDIAN_RETENTION_GATE,
            "minimum_retention_gate": FEATURE_MIN_RETENTION_GATE,
            "global_candidates": GLOBAL_P_CANDIDATES,
            "local_candidates": LOCAL_P_CANDIDATES,
        },
        "reference_sampling": {
            "global_cells_per_donor": GLOBAL_REFERENCE_CELLS_PER_DONOR,
            "local_per_donor": "min(300, floor(pilot donor 5th percentile class count))",
            "selection": "expression-blind deterministic cell-ID hash",
        },
        "batch": "processing-cohort basis residualized against intercept,disease,ancestry,sex,age; donor never projected",
        "RMT": {
            "c": "p/(n-b)",
            "BBP": "q>sqrt(c)",
            "theta_R": "(q^2-c)/(q(q+1)) above BBP; zero otherwise",
            "MP_bulk_log_MAE_gate": MP_BULK_LOG_MAE_GATE,
            "factor_subspace_median_gate": FACTOR_SUBSPACE_MEDIAN_GATE,
            "factor_fold_coverage_gate": FACTOR_FOLD_COVERAGE_GATE,
        },
        "forbidden": ["q(S,U)", "disease MI", "optimization", "hidden validation"],
    }
    protocol_path = args.outdir / "STEP3_PROTOCOL_LOCK.json"
    protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    protocol_sha = sha256_file(protocol_path)

    manifest = pd.read_csv(args.manifest)
    manifest["donor_id"] = manifest["donor_id"].astype(str)
    pilot_manifest = manifest.loc[manifest["role"] == "pilot"].copy()
    validation_ids = set(manifest.loc[manifest["role"] == "sealed_validation", "donor_id"])
    if len(pilot_manifest) != 78 or pilot_manifest["disease"].value_counts().to_dict() != {SLE: 39, CONTROL: 39}:
        raise RuntimeError("frozen pilot contract failed")
    primary_state = dict(zip(manifest["donor_id"], manifest["primary_state"].astype(str)))
    donor_meta = pilot_manifest.set_index("donor_id")
    donor_ids = sorted(pilot_manifest["donor_id"])
    donor_folds = make_donor_folds(pilot_manifest)

    log("Opening metadata and constructing pilot-only raw-row firewall")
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
        raise RuntimeError("pilot raw-row firewall failed")
    raw_x = adata.raw.X
    # Matrix columns are Ensembl IDs; technical prefixes live in feature_name.
    gene_names = np.asarray(adata.raw.var_names.astype(str))
    gene_symbols = adata.raw.var["feature_name"].astype(str).to_numpy()
    technical = np.asarray(
        [str(x).upper().startswith(("MT-", "RPL", "RPS")) for x in gene_symbols]
    )

    score_matrices = {mode: np.full((len(donor_ids), len(gene_names)), np.nan, dtype=np.float32) for mode in MODES}
    detection_matrices = {mode: np.full((len(donor_ids), len(gene_names)), np.nan, dtype=np.float32) for mode in MODES}
    log("Computing pilot-only donor-robust feature statistics")
    for donor_index, donor in enumerate(donor_ids):
        rows = pilot_obs.loc[pilot_obs["donor_id"] == donor, "_raw_row"].to_numpy(np.int64)
        counts = raw_x[rows, :].tocsr()
        normalized = log_normalize(counts)
        for mode, (column, label) in MODES.items():
            if column is None:
                local = normalized
            else:
                donor_obs = obs.iloc[rows]
                mask = donor_obs[column].astype(str).to_numpy() == label
                if int(mask.sum()) < MIN_LOCAL_SCORE_CELLS:
                    continue
                local = normalized[mask]
            mean, variance, detected = sparse_gene_stats(local)
            score_matrices[mode][donor_index] = mean_bin_score(mean, variance)
            detection_matrices[mode][donor_index] = detected.astype(np.float32)
        del counts, normalized
        if (donor_index + 1) % 10 == 0 or donor_index + 1 == len(donor_ids):
            log(f"feature pass: {donor_index + 1}/{len(donor_ids)} pilot donors")
        gc.collect()

    feature_indices: dict[str, np.ndarray] = {}
    stability_tables = []
    feature_audits = []
    for mode in MODES:
        candidates = GLOBAL_P_CANDIDATES if mode == "global" else LOCAL_P_CANDIDATES
        selected, table, eligible = freeze_features(
            mode, score_matrices[mode], detection_matrices[mode], donor_ids,
            donor_folds, gene_names, technical, candidates,
        )
        feature_indices[mode] = selected
        stability_tables.append(table)
        feature_audits.append(
            pd.DataFrame(
                {
                    "mode": mode,
                    "feature_id": gene_names[selected],
                    "feature_symbol": gene_symbols[selected],
                    "selected_rank": np.arange(1, len(selected) + 1),
                    "eligible_gene_count": int(eligible.sum()),
                }
            )
        )
        log(f"{mode}: froze p={len(selected)} features")
    pd.concat(stability_tables, ignore_index=True).to_csv(args.outdir / "FEATURE_COUNT_STABILITY.csv", index=False)
    pd.concat(feature_audits, ignore_index=True).to_csv(args.outdir / "FROZEN_FEATURES.csv", index=False)
    del score_matrices, detection_matrices
    gc.collect()

    mode_models: dict[str, dict[str, object]] = {}
    all_factor_tables = []
    all_spectra = []
    reference_manifest_rows = []
    mode_qc_rows = []
    for mode, (column, label) in MODES.items():
        log(f"{mode}: constructing donor-balanced reference")
        rows, per_donor, basis_donors = balanced_reference_rows(pilot_obs, mode, column, label)
        transformed, metadata, mean, sd = mode_reference_matrix(raw_x, obs, rows, feature_indices[mode])
        fit = fit_spectrum(transformed, metadata, mode)
        stability = factor_stability(transformed, metadata, fit, donor_folds, mode)
        retained = stability["retained_reference_factor"].to_numpy(bool)
        if mode == "global" and int(retained.sum()) < 3:
            raise RuntimeError("global reference has fewer than three stable BBP factors")
        if mode != "global" and int(retained.sum()) < 1:
            raise RuntimeError(f"{mode} has no stable BBP factor")
        if fit["bulk_log_mae"] > MP_BULK_LOG_MAE_GATE:
            raise RuntimeError(f"{mode} MP bulk gate failed: {fit['bulk_log_mae']:.4f}")
        active_loadings = np.asarray(fit["loadings"])
        retained_loadings = active_loadings[:, retained]
        retained_ids = stability.loc[retained, "factor_id"].to_numpy(str)
        active_idx = np.asarray(fit["active_index"], dtype=int)
        retained_active_positions = np.flatnonzero(retained)
        retained_spectral = active_idx[retained_active_positions]
        model = {
            "mode": mode,
            "feature_indices": feature_indices[mode],
            "features": gene_names[feature_indices[mode]],
            "feature_symbols": gene_symbols[feature_indices[mode]],
            "mean": mean,
            "sd": sd,
            "loadings": retained_loadings,
            "factor_ids": retained_ids,
            "eigenvalues": np.asarray(fit["eigenvalues"])[retained_spectral],
            "q_reference": np.asarray(fit["q_hat_all"])[retained_spectral],
            "theta_R_reference": np.asarray(fit["theta_all"])[retained_spectral],
            "h_batch_reference": np.asarray(fit["h_batch"])[retained_active_positions],
            "c_reference": float(fit["c"]),
            "tau2_reference": float(fit["tau2"]),
            "MP_edge": float(fit["edge"]),
            "batch_rank": int(fit["batch_rank"]),
            "n_effective": int(fit["n_effective"]),
            "reference_cells_per_donor": per_donor,
            "reference_donors": np.asarray(basis_donors),
        }
        mode_models[mode] = model
        stability["c_reference"] = fit["c"]
        stability["MP_edge"] = fit["edge"]
        stability["tau2"] = fit["tau2"]
        all_factor_tables.append(stability)
        all_spectra.append(
            pd.DataFrame(
                {
                    "mode": mode,
                    "spectral_rank": np.arange(1, len(fit["eigenvalues"]) + 1),
                    "sample_eigenvalue": fit["eigenvalues"],
                    "normalized_eigenvalue": fit["normalized"],
                    "q_hat": fit["q_hat_all"],
                    "BBP_active": fit["active"],
                    "theta_R": fit["theta_all"],
                    "c": fit["c"],
                    "MP_edge": fit["edge"],
                    "tau2": fit["tau2"],
                }
            )
        )
        ref_meta = obs.iloc[rows][["donor_id", "disease", "ancestry", "Processing_Cohort"]].copy()
        ref_meta.insert(0, "mode", mode)
        ref_meta.insert(1, "raw_row", rows)
        ref_meta.insert(2, "cell_id", obs.index[rows].astype(str))
        reference_manifest_rows.append(ref_meta)
        mode_qc_rows.append(
            {
                "mode": mode,
                "p_X": len(feature_indices[mode]),
                "reference_donors": len(basis_donors),
                "reference_cells_per_donor": per_donor,
                "reference_cells": len(rows),
                "batch_rank_b": fit["batch_rank"],
                "n_effective": fit["n_effective"],
                "c": fit["c"],
                "MP_bulk_log_MAE": fit["bulk_log_mae"],
                "BBP_active_factors": len(fit["active_index"]),
                "retained_stable_factors": int(retained.sum()),
            }
        )
        np.savez_compressed(
            args.outdir / f"FROZEN_{mode.upper()}_RMT_BASIS.npz",
            features=model["features"], feature_symbols=model["feature_symbols"],
            mean=mean, sd=sd,
            loadings=retained_loadings, factor_ids=retained_ids,
            eigenvalues=model["eigenvalues"], q_reference=model["q_reference"],
            theta_R_reference=model["theta_R_reference"],
            h_batch_reference=model["h_batch_reference"],
            c_reference=np.asarray([model["c_reference"]]),
            tau2_reference=np.asarray([model["tau2_reference"]]),
            MP_edge=np.asarray([model["MP_edge"]]),
            batch_rank=np.asarray([model["batch_rank"]]),
            reference_cells_per_donor=np.asarray([per_donor]),
            reference_donors=np.asarray(basis_donors),
        )
        del transformed
        gc.collect()

    factor_table = pd.concat(all_factor_tables, ignore_index=True)
    factor_table.to_csv(args.outdir / "RMT_FACTOR_STABILITY.csv", index=False)
    pd.concat(all_spectra, ignore_index=True).to_csv(args.outdir / "REFERENCE_SPECTRA.csv", index=False)
    pd.concat(reference_manifest_rows, ignore_index=True).to_csv(args.outdir / "REFERENCE_CELL_MANIFEST.csv", index=False)
    mode_qc = pd.DataFrame(mode_qc_rows)
    mode_qc.to_csv(args.outdir / "RMT_REFERENCE_QC.csv", index=False)

    if args.reference_only:
        adata.file.close()
        summary = {
            "status": "PASS_RMT_REFERENCE", "pilot_donors": len(donor_ids),
            "pilot_primary_cells": len(pilot_obs), "validation_expression_rows_read": 0,
            "normalization": "all_gene_UMI", "mode_results": mode_qc.to_dict(orient="records"),
            "cell_labels": "unchanged published annotations; retrospective evaluation",
            "annotation_audit": "not run; not used by the existing primary analysis",
            "disease_label_used_for_protected_batch_basis": True,
        }
        (args.outdir / "STEP3_SUMMARY.json").write_text(json.dumps(summary, indent=2)+"\n")
        (args.outdir / "STEP3_STATUS.txt").write_text("PASS_RMT_REFERENCE\n")
        files = sorted(p for p in args.outdir.iterdir() if p.is_file() and p.name != "CHECKSUMS.sha256")
        (args.outdir / "CHECKSUMS.sha256").write_text("".join(f"{sha256_file(p)}  {p.name}\n" for p in files))
        log(json.dumps(summary, indent=2))
        return

    # Freeze a pilot-trained annotation rule in the Global RMT score space.
    log("Projecting pilot cells into the frozen Global basis for donor-blocked annotation")
    global_model = mode_models["global"]
    score_blocks = []
    broad_blocks = []
    fine_blocks = []
    donor_blocks = []
    metadata_blocks = []
    for donor_index, donor in enumerate(donor_ids):
        rows = pilot_obs.loc[pilot_obs["donor_id"] == donor, "_raw_row"].to_numpy(np.int64)
        counts = raw_x[rows, :].tocsr()
        dense = log_normalize(counts)[:, global_model["feature_indices"]].toarray().astype(np.float32)
        standardized = ((dense - global_model["mean"]) / global_model["sd"]).astype(np.float32)
        scores = standardized @ global_model["loadings"]
        score_blocks.append(scores.astype(np.float32))
        broad_blocks.append(obs.iloc[rows]["author_cell_type"].astype(str).to_numpy())
        fine_blocks.append(obs.iloc[rows]["ct_cov"].astype(object).to_numpy())
        donor_blocks.append(np.repeat(donor, len(rows)))
        metadata_blocks.append(obs.iloc[rows][["donor_id", "disease", "ancestry", "sex", "age", "Processing_Cohort"]])
        if (donor_index + 1) % 10 == 0 or donor_index + 1 == len(donor_ids):
            log(f"annotation projection: {donor_index + 1}/{len(donor_ids)} pilot donors")
        del counts, dense, standardized
        gc.collect()
    scores = np.vstack(score_blocks)
    broad = np.concatenate(broad_blocks)
    fine = np.concatenate(fine_blocks)
    donors_array = np.concatenate(donor_blocks)
    annotation_metadata = pd.concat(metadata_blocks, ignore_index=True)
    # Normalize factor axes and remove the protected technical batch component.
    score_scale = np.std(scores, axis=0, ddof=1)
    score_scale[score_scale <= 1e-12] = 1.0
    scores = scores / score_scale
    batch_all = protected_batch_basis(annotation_metadata)
    if batch_all["rank"]:
        scores = scores - batch_all["q"] @ (batch_all["q"].T @ scores)
    annotation_tables = []
    annotation_models = {}
    for task, labels in (("broad", broad), ("fine", fine)):
        metrics, model = annotation_cv(scores, labels, donors_array, donor_folds, task)
        annotation_tables.append(metrics)
        annotation_models[task] = model
        payload = {
            "method": np.asarray([model["method"]]),
            "classes": np.asarray(model["classes"]),
            "factor_ids": global_model["factor_ids"],
            "score_scale": score_scale,
            "centroids": np.asarray(model.get("centroids", np.empty((0, scores.shape[1])))),
        }
        if "coef" in model:
            payload["coef"] = np.asarray(model["coef"])
            payload["intercept"] = np.asarray(model["intercept"])
        np.savez_compressed(args.outdir / f"FROZEN_{task.upper()}_ANNOTATOR.npz", **payload)
    annotation_metrics = pd.concat(annotation_tables, ignore_index=True)
    annotation_metrics.to_csv(args.outdir / "DONOR_BLOCKED_ANNOTATION_CV.csv", index=False)
    selected_metrics = annotation_metrics.loc[annotation_metrics["selected"]]
    target_f1 = {}
    for label, gate in ANNOTATION_TARGET_F1_GATES.items():
        task = "broad" if label == "cM" else "fine"
        row = selected_metrics.loc[selected_metrics["task"] == task].iloc[0]
        target_f1[label] = float(row[f"F1_{label}"])
    annotation_pass = all(target_f1[label] >= gate for label, gate in ANNOTATION_TARGET_F1_GATES.items())

    adata.file.close()
    checks = {
        "pilot_donors_exactly_78": len(donor_ids) == 78,
        "validation_expression_rows_read": 0,
        "all_four_MP_bulk_gates": bool((mode_qc["MP_bulk_log_MAE"] <= MP_BULK_LOG_MAE_GATE).all()),
        "global_at_least_three_stable_factors": int(mode_qc.loc[mode_qc["mode"] == "global", "retained_stable_factors"].iloc[0]) >= 3,
        "each_local_at_least_one_stable_factor": bool((mode_qc.loc[mode_qc["mode"] != "global", "retained_stable_factors"] >= 1).all()),
        "annotation_target_F1_gates": bool(annotation_pass),
        "q_depth_law_fit": False,
        "disease_MI_computed": False,
        "optimization_run": False,
        "hidden_validation_run": False,
    }
    status = "PASS" if all(v is True or v == 0 for v in checks.values()) else "HOLD"
    # Explicit booleans above include intentional false forbidden actions.
    required_pass = [
        checks["pilot_donors_exactly_78"],
        checks["validation_expression_rows_read"] == 0,
        checks["all_four_MP_bulk_gates"],
        checks["global_at_least_three_stable_factors"],
        checks["each_local_at_least_one_stable_factor"],
        checks["annotation_target_F1_gates"],
        not checks["q_depth_law_fit"],
        not checks["disease_MI_computed"],
        not checks["optimization_run"],
        not checks["hidden_validation_run"],
    ]
    status = "PASS" if all(required_pass) else "HOLD"

    summary = {
        "status": status,
        "protocol_sha256": protocol_sha,
        "step2_manifest_sha256": expected_manifest_sha,
        "pilot_donors": len(donor_ids),
        "pilot_primary_cells": int(len(pilot_obs)),
        "validation_expression_rows_read": 0,
        "mode_results": mode_qc.to_dict(orient="records"),
        "annotation_selected_methods": {k: v["method"] for k, v in annotation_models.items()},
        "annotation_target_F1": target_f1,
        "checks": checks,
        "formulas": {
            "normalization": "log1p(10000*C/L)",
            "batch_projector": "P_B=G_perp(G_perp'G_perp)^dagger G_perp'",
            "corrected_data": "X_corr=(I-P_B)X",
            "aspect_ratio": "c=p/(n-b)",
            "BBP": "q>sqrt(c)",
            "theta_R": "(q^2-c)/(q(q+1)) above BBP; 0 otherwise",
            "projection": "Z(S,U)=X_corr(S,U)V_ref",
        },
    }
    (args.outdir / "STEP3_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    report_lines = [
        "# SLE disease application: Step 3 pilot-only RMT reference freeze",
        "",
        f"**Decision: {status}**",
        "",
        f"Only {len(donor_ids)} frozen pilot donors ({len(pilot_obs):,} primary-state cells) were eligible for raw-count access. Validation expression rows read: 0.",
        "",
        "## Frozen reference results",
        "",
    ]
    for row in mode_qc.to_dict(orient="records"):
        report_lines.append(
            f"- {row['mode']}: p={row['p_X']}, {row['reference_donors']} balanced donors x {row['reference_cells_per_donor']} cells, "
            f"MP log-MAE={row['MP_bulk_log_MAE']:.4f}, BBP-active={row['BBP_active_factors']}, stable retained={row['retained_stable_factors']}."
        )
    report_lines += [
        "",
        "## Locked interpretation",
        "",
        "The full-depth pilot RNA is only the loading reference. It is not Y and is not an RI denominator. Y remains the donor SLE/healthy label. Every later shallow design must use the frozen transform and project directly onto V_ref; an independent SVD or target-specific feature selection is prohibited.",
        "",
        "Technical processing cohort is removed only in the subspace orthogonal to protected disease, ancestry, sex and age covariates. Donor identity is never projected out.",
        "",
        "## Annotation lock",
        "",
        f"Selected broad annotator: {annotation_models['broad']['method']}; selected fine annotator: {annotation_models['fine']['method']}.",
        f"Donor-blocked target F1: cM={target_f1['cM']:.3f}, T4_naive={target_f1['T4_naive']:.3f}, CytoT_GZMH+={target_f1['CytoT_GZMH+']:.3f}.",
        "Published full-data annotations were training labels in pilot only; the frozen pilot-trained classifier must annotate validation RNA.",
        "",
        "No q(S,U), disease MI, optimization, or hidden validation was run.",
    ]
    (args.outdir / "STEP3_REPORT.md").write_text("\n".join(report_lines) + "\n")
    (args.outdir / "STEP3_STATUS.txt").write_text(status + "\n")
    audit = [
        "scope=78_frozen_pilot_donors_primary_state_only",
        f"pilot_raw_rows_read={len(pilot_obs)}",
        "validation_raw_rows_read=0",
        "gene_specific_validation_expression_read=FALSE",
        "donor_residualized=FALSE",
        "disease_protected_during_batch_residualization=TRUE",
        "q_depth_law_fit=FALSE",
        "disease_MI_computed=FALSE",
        "optimization_run=FALSE",
        "hidden_validation_run=FALSE",
    ]
    (args.outdir / "ACCESS_AUDIT.txt").write_text("\n".join(audit) + "\n")
    files = sorted(p for p in args.outdir.iterdir() if p.is_file() and p.name != "CHECKSUMS.sha256")
    with (args.outdir / "CHECKSUMS.sha256").open("w") as handle:
        for path in files:
            handle.write(f"{sha256_file(path)}  {path.name}\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
