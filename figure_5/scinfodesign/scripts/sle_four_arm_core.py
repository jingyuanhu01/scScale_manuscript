"""Fixed-panel metrics and vectorized equivalents of historical SLE WLS.

No design optimization, feature selection, or target-cohort modification.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from run_sle_step9_one_time_validation import CELL_TYPES_S3, SLE, independent_columns, bh_adjust

ANCESTRIES = ("Asian", "European American")


def wls_many(values, weights, frame, ancestry, with_p=True):
    """Same nuisance design, normalized weights, and HC3 as meta_wls_effect.

    Columns are mapped genes within one cell class. All mapped genes must share
    the same missing-donor mask (absent cell class), as in historical pseudobulk.
    """
    values = np.asarray(values, float)
    weights = np.asarray(weights, float)
    out = np.full(values.shape[1], np.nan)
    finite = np.isfinite(values)
    if values.shape[1] == 0:
        return out, out.copy()
    if not np.all(finite == finite[:, :1]):
        raise ValueError("Unexpected gene-specific missingness; cannot share WLS mask")
    use = (frame.ancestry.astype(str).to_numpy() == ancestry) & finite[:, 0] & np.isfinite(weights) & (weights > 0)
    sub = frame.loc[use].reset_index(drop=True)
    if len(sub) < 12 or sub.disease.nunique() < 2:
        return out, out.copy()
    age = sub.age.to_numpy(float)
    age = (age - age.mean()) / max(float(age.std()), 1e-12)
    x = np.column_stack([np.ones(len(sub)), sub.disease.astype(str).eq(SLE).to_numpy(float),
                         sub.sex.astype(str).eq("male").to_numpy(float), age,
                         *[sub[f"cohort_fraction_{i}"].to_numpy(float) for i in (1, 2, 3)]])
    keep = independent_columns(x)
    if 1 not in keep:
        return out, out.copy()
    pos = int(np.flatnonzero(keep == 1)[0])
    root = np.sqrt(weights[use] / weights[use].mean())
    xw = x[:, keep] * root[:, None]
    yw = values[use] * root[:, None]
    bread = np.linalg.pinv(xw.T @ xw)
    beta = bread @ (xw.T @ yw)
    effect = beta[pos]
    if not with_p:
        return effect, out
    resid = yw - xw @ beta
    hat = np.sum((xw @ bread) * xw, axis=1)
    adjusted = resid / np.maximum(1. - hat, 1e-6)[:, None]
    leverage = xw @ bread[:, pos]
    se = np.sqrt(np.maximum(np.sum((adjusted * leverage[:, None]) ** 2, axis=0), 0.))
    p = np.full_like(effect, np.nan)
    valid = se > 0
    p[valid] = 2 * norm.sf(np.abs(effect[valid] / se[valid]))
    return effect, p


def effect_vectors(gene_cube, weights, target, entries, mapped, gene_lookup, with_p=True):
    # cube: donor x cell class x original Table-S3 gene index.
    estimates = np.full((len(CELL_TYPES_S3), 2, len(mapped)), np.nan)
    pvalues = np.full_like(estimates, np.nan)
    for c in range(len(CELL_TYPES_S3)):
        for a, ancestry in enumerate(ANCESTRIES):
            effect, p = wls_many(gene_cube[:, c, :][:, mapped], weights, target, ancestry, with_p)
            estimates[c, a, mapped], pvalues[c, a, mapped] = effect, p
    ci = np.asarray([CELL_TYPES_S3.index(c) for c in entries.cell_type])
    ai = np.asarray([0 if a == "Asian" else 1 for a in entries.ancestry])
    gi = np.asarray([gene_lookup[g] for g in entries.gene])
    return estimates[ci, ai, gi], pvalues[ci, ai, gi]


def strict_nrmse(effect, reference, panel):
    """Full-defined fixed panel; any missing entry invalidates primary metric."""
    x, y = np.asarray(effect)[panel], np.asarray(reference)[panel]
    if not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
        return np.nan
    denominator = float(y @ y)
    return float(np.sqrt(np.sum((x - y) ** 2) / denominator)) if denominator > 1e-12 else np.nan


def panel_metrics(effect, p, reference, full_p, panel):
    q, fq = bh_adjust(p), bh_adjust(full_p)
    x, y = np.asarray(effect)[panel], np.asarray(reference)[panel]
    valid = np.isfinite(x) & np.isfinite(y)
    full_sig = panel & np.isfinite(reference) & (fq <= .05)
    selected_sig = panel & np.isfinite(effect) & (q <= .05)
    overlap = full_sig & selected_sig
    precision = overlap.sum() / selected_sig.sum() if selected_sig.any() else np.nan
    recall = overlap.sum() / full_sig.sum() if full_sig.any() else np.nan
    return {
        "NRMSE_fixed_full_panel": strict_nrmse(effect, reference, panel),
        "fixed_full_panel_entries": int(panel.sum()), "missing_fixed_panel_entries": int((~valid).sum()),
        "coverage_fraction": float(valid.mean()),
        "effect_Pearson_paired_available": float(np.corrcoef(x[valid], y[valid])[0, 1]) if valid.sum() > 2 else np.nan,
        "effect_sign_agreement_paired_available": float(np.mean(np.sign(x[valid]) == np.sign(y[valid]))) if valid.any() else np.nan,
        "full_panel_BH05_discoveries": int(full_sig.sum()), "design_panel_BH05_discoveries": int(selected_sig.sum()),
        "panel_reference_discovery_precision": float(precision), "panel_reference_discovery_recall": float(recall),
        "panel_reference_discovery_F1": float(2 * precision * recall / (precision + recall)) if np.isfinite(precision + recall) and precision + recall > 0 else np.nan,
        "panel_sign_aware_recall": float((overlap & (np.sign(effect) == np.sign(reference))).sum() / full_sig.sum()) if full_sig.any() else np.nan,
    }
