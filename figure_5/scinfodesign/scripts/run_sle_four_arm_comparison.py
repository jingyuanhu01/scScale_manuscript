#!/usr/bin/env python3
"""Frozen-Optimal, four-arm retrospective SLE comparison; immutable old outputs.

Freeze a supplemental protocol, audit unchanged author-QC cells, replay the
historical reference, materialize three new allocations, and run paired donor
bootstrap. No RMT reoptimization or new cell filtering is permitted.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

from run_sle_isocost_resource_audit import ROOT, BASE, DEFAULT_H5AD, read_obs_column, sum_csr_rows
from run_sle_step9_one_time_validation import (
    CELL_ORDER_SEED, THINNING_SEED, BOOTSTRAP_SEED, CELL_TYPES_S3,
    thin_union, pseudobulk_logcpm, sha256, stable_hash,
)
from run_sle_step5_disease_mi import MODE_FILES
from sle_step9_validation_analysis import (
    PRIMARY, FULL, EXPECTED, stratified_indices, primary_biology_values, endpoint_estimate,
)
from sle_four_arm_core import effect_vectors, strict_nrmse, panel_metrics

AUDIT = ROOT / "scinfodesign/outputs/194_sle_isocost_resource_audit"
OLD = BASE / "evaluation"
DEFAULT_OUT = ROOT / "scinfodesign/outputs/197_sle_four_arm_comparison"
ARM_MAP = {"Optimal_frozen": PRIMARY, "Intermediate_1": "D_INTERMEDIATE_1",
           "Intermediate_2": "D_INTERMEDIATE_2", "Cells_max": "D_CELLS_MAX"}
ARMS = list(ARM_MAP.values())
DATASETS = ARMS + [FULL]
BOOTSTRAPS = 1000


def log(text):
    print(text, flush=True)


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def json_out(path, payload):
    path.write_text(json.dumps(clean_json(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def source_files():
    paths = {"target": BASE / "planning/TARGET_DONORS.csv", "design": BASE / "planning/READS_AWARE_OPTIMUM.json",
             "old_lock": OLD / "STEP9_EXECUTION_LOCK.json", "gene_mapping": OLD / "FROZEN_S3_GENE_AVAILABILITY.csv",
             "old_effects": OLD / "DE302_EFFECT_RECOVERY.csv", "old_biology": OLD / "DONOR_BIOLOGY_SUMMARIES.csv",
             "old_sentinels": OLD / "BIOLOGICAL_SENTINEL_EFFECTS.csv", "old_realization": OLD / "DATASET_REALIZATION_BY_DONOR.csv",
             "module_reference": OLD / "PILOT_FROZEN_MODULE_STANDARDIZATION.csv",
             "candidate_designs": AUDIT / "FIVE_DESIGN_CANDIDATES.csv",
             "candidate_quotas": AUDIT / "DONOR_RESOURCE_PREFLIGHT.csv",
             "table_s3": ROOT / "scinfodesign/outputs/147_sle_step8_v2_descriptive_validation_protocol/FROZEN_ORIGINAL_TABLE_S3_DE_MODULES.csv"}
    for mode, filename in MODE_FILES.items():
        paths["basis_" + mode] = BASE / "step3_reference" / filename
    for name in ("run_sle_four_arm_comparison.py", "sle_four_arm_core.py", "run_sle_step9_one_time_validation.py",
                 "sle_step9_validation_analysis.py", "run_sle_isocost_resource_audit.py"):
        paths["code_" + name] = ROOT / "scinfodesign/scripts" / name
    return paths


def freeze(out, h5ad):
    if out.exists():
        raise FileExistsError("Use a new directory; historical results and existing runs are immutable")
    paths = source_files()
    hashes = {name: sha256(path) for name, path in paths.items()}
    lock = json.loads(paths["old_lock"].read_text())
    if hashes["design"] != lock["input_checksums"]["design"]:
        raise ValueError("Historical design checksum mismatch")
    if hashes["table_s3"] != lock["input_checksums"]["table_s3"]:
        raise ValueError("Historical Table S3 checksum mismatch")
    target = pd.read_csv(paths["target"], dtype={"donor_id": str}).sort_values("donor_id").reset_index(drop=True)
    if len(target) != 256 or target.donor_id.duplicated().any():
        raise ValueError("Target must remain the original 256 donors")
    all_designs = pd.read_csv(paths["candidate_designs"])
    designs = all_designs.set_index("design_id").loc[list(ARM_MAP)].reset_index()
    designs["source_design_id"] = designs.design_id
    designs["dataset_id"] = designs.design_id.map(ARM_MAP)
    resources = pd.read_csv(paths["candidate_quotas"], dtype={"donor_id": str})
    resources = resources.loc[resources.design_id.isin(ARM_MAP)].copy()
    resources["dataset_id"] = resources.design_id.map(ARM_MAP)
    if len(resources) != 4 * 256:
        raise ValueError("Incomplete four-arm quota table")
    old_effects = pd.read_csv(paths["old_effects"])
    universe = old_effects[["gene", "module", "cell_type", "ancestry", "original_paper_logFC", "full_effect", "full_p", "full_FDR"]].copy()
    universe["in_primary_panel"] = np.isfinite(universe.full_effect)
    if universe[["gene", "cell_type", "ancestry"]].duplicated().any():
        raise ValueError("Duplicate effect-panel key")
    protocol = {
        "version": "SLE_FOUR_ARM_SUPPLEMENT_V1", "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "supplemental retrospective within-study comparison, not independent validation or original preregistration",
        "original_Optimal_and_256_donor_study_unchanged": True, "new_optimization_permitted": False,
        "donors": 256, "historical_pilot_donors_included": 78,
        "datasets": DATASETS, "Full_is_biological_reference_not_isocost_arm": True,
        "planned_budget_raw_GEX_read_pairs": float(designs.nominal_design_raw_read_pairs.iloc[0]),
        "budget_scope": "nominal raw GEX read pairs from frozen central bridge; no measured FASTQ/monetary cost equality claim",
        "capacity_shortfalls": "retain and flag; never refill/remove donors or retune S/R",
        "depth_shortfalls": "p=min(1, target_U/mean_full_all_gene_UMI_of_selected_cells); retain and flag; no upsampling",
        "QC": "reuse original public author-QC cell universe; audit only; no new thresholds or doublet filtering",
        "cell_order_seed": CELL_ORDER_SEED, "cell_order": "historical blake2b8 hash of seed|donor|cell_id; nested prefix without replacement",
        "comparator_donor_quotas": "exact output194 quotas, capped equal allocation; no reallocation",
        "thinning_seed_base": THINNING_SEED,
        "thinning_seed_rule": "(base + stable_hash(dataset_id|donor_id)) modulo (2**32-1); historical IDs preserved for Optimal and Full",
        "thinning_scope": "RNA UMI counts with original union-gene sampling plus binomial non-union library counts; not raw-read thinning",
        "preprocessing": "same raw.X, gene union, author labels, all-gene denominators, log1p CPM pseudobulk and pilot-frozen IFN module standardization",
        "disease_estimator": "historical ancestry-stratified cell-count-weighted WLS; adjust sex, standardized age, cohort fractions; HC3 SE",
        "primary_metric": "NRMSE=sqrt(sum((beta_arm-beta_Full)^2)/sum(beta_Full^2)) on fixed Full-estimable Table S3 effect entries",
        "primary_panel_entries": int(universe.in_primary_panel.sum()),
        "primary_missingness": "any missing effect on fixed panel invalidates NRMSE; report coverage; do not shrink panel separately by arm",
        "secondary_metrics": ["seven historical SLE sentinel effects and directions", "paired available-effect Pearson and sign agreement with explicit coverage",
                              "BH .05 precision/recall/F1 relative to Full discoveries within frozen Table S3 panel, not genome-wide truth"],
        "RI_role": "not a decision metric in this supplement; original RI results remain frozen; no new RMT fit",
        "bootstrap_repeats": BOOTSTRAPS, "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_unit": "donor, resample with replacement within disease x ancestry; identical indices for all four arms and Full",
        "bootstrap_effect_reestimation": "recompute WLS effects and Full reference on each shared donor resample",
        "bootstrap_panel": "same Full-point-estimable panel in every draw; invalidate all-arm primary draw if any arm/Full missing",
        "minimum_complete_draws_for_CI": 950,
        "primary_contrasts": "NRMSE_Optimal - NRMSE_comparator; negative favors Optimal",
        "intervals": "95% paired percentile CI plus Bonferroni-adjusted 98.3333% intervals for three primary contrasts; not causal inference",
        "uncertainty_scope": "donor uncertainty conditional on one frozen cell/thinning realization; not multi-seed cell variability or independent validation",
        "parameter_changes_after_new_results": False,
        "replay_gate": "reconstructed Optimal/Full effects, p-values and donor biology must match old artifacts before new comparisons are reported",
        "source_paths": {name: str(path) for name, path in paths.items()}, "source_sha256": hashes,
        "h5ad_path": str(h5ad.resolve()), "h5ad_bytes": h5ad.stat().st_size,
        "historical_h5ad_sha256_not_rehashed": lock["input_checksums"]["h5ad"],
    }
    out.mkdir(parents=True)
    json_out(out / "PROTOCOL_LOCK.json", protocol)
    target.to_csv(out / "TARGET_DONORS.csv", index=False)
    designs.to_csv(out / "FOUR_ARM_DESIGN_LOCK.csv", index=False)
    resources.to_csv(out / "DONOR_QUOTA_LOCK.csv", index=False)
    universe.to_csv(out / "EVALUATION_UNIVERSE_LOCK.csv", index=False)
    snap = out / "source_snapshot"
    snap.mkdir()
    for name, path in paths.items():
        if name.startswith("code_"):
            (snap / path.name).write_bytes(path.read_bytes())
    tests = ROOT / "scinfodesign/tests/test_sle_four_arm_comparison.py"
    (snap / tests.name).write_bytes(tests.read_bytes())
    json_out(out / "LOCK_CHECKSUMS.json", {p.name: sha256(p) for p in out.iterdir() if p.is_file()})
    log(f"SUPPLEMENTAL PROTOCOL FROZEN: {int(universe.in_primary_panel.sum())} primary effects, 4 arms, {BOOTSTRAPS} shared donor bootstraps")
    return protocol


def verify_lock(out):
    for name, expected in json.loads((out / "LOCK_CHECKSUMS.json").read_text()).items():
        if sha256(out / name) != expected:
            raise ValueError(f"Frozen protocol artifact changed: {name}")
    protocol = json.loads((out / "PROTOCOL_LOCK.json").read_text())
    for name, path in protocol["source_paths"].items():
        if sha256(Path(path)) != protocol["source_sha256"][name]:
            raise ValueError(f"Source changed: {name}")
    return protocol


def qc_and_load_raw(h5ad, target, out):
    """Raw-count audit only; approved historical QC overrides new default filtering."""
    qc = out / "qc"
    qc.mkdir()
    with h5py.File(h5ad, "r") as handle:
        obs = {}
        for name in ("donor_id", "disease_state", "author_cell_type", "ct_cov"):
            node = handle["obs"][name]
            if name in ("author_cell_type", "ct_cov") and isinstance(node, h5py.Group):
                codes = node["codes"][:]
                categories = np.asarray([v.decode() if isinstance(v, bytes) else str(v) for v in node["categories"][:]], dtype=object)
                obs[name] = np.where(codes >= 0, categories[np.maximum(codes, 0)], "nan")
            else:
                obs[name] = read_obs_column(handle["obs"], name)
        obs["cell_id"] = read_obs_column(handle["obs"], handle["obs"].attrs["_index"])
        symbols = read_obs_column(handle["raw/var"], "feature_name")
        feature_ids = read_obs_column(handle["raw/var"], handle["raw/var"].attrs["_index"])
        species = read_obs_column(handle["raw/var"], "feature_reference")
        if set(species) != {"NCBITaxon:9606"}:
            raise ValueError("Unexpected organism annotation; mitochondrial rule needs review")
        mito = np.char.startswith(symbols.astype(str), "MT-")
        if not mito.any() or not {"MT-ND1", "MT-CO1", "MT-CYB"}.issubset(set(symbols[mito])):
            raise ValueError("Mitochondrial annotation cannot be established confidently")
        node = handle["raw/X"]
        if node.attrs["encoding-type"] != "csr_matrix":
            raise ValueError("Expected raw CSR counts")
        ptr = node["indptr"][:]
        shape = tuple(int(x) for x in node.attrs["shape"])
        n = shape[0]
        data = np.empty(node["data"].shape, dtype=np.float32)
        indices = np.empty(node["indices"].shape, dtype=np.int32)
        total, genes, mt_counts = np.zeros(n), np.zeros(n, np.int32), np.zeros(n)
        for row0 in range(0, n, 5000):
            row1 = min(row0 + 5000, n)
            start, stop = int(ptr[row0]), int(ptr[row1])
            values = node["data"][start:stop]
            cols = node["indices"][start:stop]
            if np.any(values < 0) or np.any(~np.isfinite(values)) or np.any(values != np.rint(values)):
                raise ValueError("Raw count validity failed")
            data[start:stop], indices[start:stop] = values, cols
            local_ptr = ptr[row0:row1 + 1] - start
            total[row0:row1] = sum_csr_rows(values, local_ptr)
            genes[row0:row1] = sum_csr_rows(values > 0, local_ptr)
            mt_counts[row0:row1] = sum_csr_rows(np.where(mito[cols], values, 0), local_ptr)
            if row0 % 200000 == 0:
                log(f"Raw count/QC audit: {row1:,}/{n:,} cells")
    primary_state = dict(zip(target.donor_id, target.primary_state))
    scope = np.asarray([d in primary_state and s == primary_state[d] for d, s in zip(obs["donor_id"], obs["disease_state"])])
    if int(scope.sum()) != int(target.n_primary_cells.sum()) or np.any(total[scope] <= 0):
        raise ValueError("Historical target scope or zero-library check failed")
    pct = np.divide(100 * mt_counts, total, out=np.zeros_like(total), where=total > 0)
    idx = np.flatnonzero(scope)
    np.savez_compressed(qc / "PRE_FILTER_CELL_METRICS.npz", raw_row=idx,
        cell_ids=obs["cell_id"][idx].astype(str), donor_ids=obs["donor_id"][idx].astype(str),
        total_counts=total[idx], n_genes=genes[idx], pct_mito=pct[idx],
        retained_after_additional_QC=np.ones(len(idx), dtype=bool))
    rows = []
    for donor in target.donor_id:
        use = scope & (obs["donor_id"] == donor)
        row = {"donor_id": donor, "before_additional_QC": int(use.sum()), "removed": 0,
               "retained": int(use.sum()), "retained_fraction": 1.}
        for name, values in [("total_counts", total), ("n_genes", genes), ("pct_mito", pct)]:
            for q, label in [(.05, "q05"), (.5, "median"), (.95, "q95")]:
                row[f"{name}_{label}"] = float(np.quantile(values[use], q))
        rows.append(row)
    by_donor = pd.DataFrame(rows)
    by_donor.to_csv(qc / "DONOR_QC_DISTRIBUTIONS_AND_RETENTION.csv", index=False)
    pd.DataFrame({"feature_id": feature_ids[mito], "symbol": symbols[mito]}).to_csv(qc / "MITOCHONDRIAL_FEATURE_RULE.csv", index=False)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.5))
    for ax, values, label in zip(axes[:3], [total[idx], genes[idx], pct[idx]], ["total_counts", "n_genes", "pct_mito"]):
        ax.hist(values, bins=100, color="#507b9f")
        ax.set_yscale("log"); ax.set_xlabel(label); ax.set_ylabel("Cells (log)")
    sample = idx[::max(1, len(idx) // 20000)]
    dots = axes[3].scatter(total[sample], genes[sample], c=pct[sample], s=2, cmap="viridis", alpha=.4)
    axes[3].set(xscale="log", yscale="log", xlabel="total_counts", ylabel="n_genes")
    fig.colorbar(dots, ax=axes[3], label="pct_mito")
    fig.suptitle("Before additional QC; author-QC cells unchanged")
    fig.tight_layout(); fig.savefig(qc / "PRE_FILTER_GLOBAL_DISTRIBUTIONS.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(13, 7))
    for ax, name in zip(axes, ["total_counts", "n_genes", "pct_mito"]):
        med = by_donor[f"{name}_median"].to_numpy()
        ax.errorbar(np.arange(len(by_donor)), med,
            yerr=[med - by_donor[f"{name}_q05"], by_donor[f"{name}_q95"] - med], fmt=".", alpha=.6)
        ax.set_ylabel(name + " (q05–q95)")
    axes[-1].set_xlabel("Donor index; identifiers in accompanying CSV")
    fig.suptitle("Before = after additional QC: 100% of historical eligible cells retained")
    fig.tight_layout(); fig.savefig(qc / "PRE_POST_UNCHANGED_DONOR_DISTRIBUTIONS.png", dpi=150); plt.close(fig)
    qc_params = {
        "date_utc": datetime.now(timezone.utc).isoformat(), "raw_assay": "raw.X; original all-gene UMI matrix",
        "organism": "Homo sapiens / NCBITaxon:9606", "mitochondrial_rule": "feature_name starts MT-, verified against raw feature annotations",
        "mitochondrial_features_present": int(mito.sum()),
        "metric_definitions": {"total_counts": "sum all raw genes", "n_genes": "genes with raw count > 0", "pct_mito": "100 * annotated assayed MT- gene counts / all-gene counts"},
        "skill_default_thresholds_not_applied": {"n_genes_min": 200, "pct_mito_max": 15},
        "final_additional_thresholds": None, "additional_doublet_removal": False,
        "reason_for_deviation": "user requires unchanged historical author-QC universe and preprocessing for fair frozen-Optimal comparison",
        "original_author_numeric_QC_thresholds": "not reconstructed here; public processed cell set and historical eligibility reused exactly",
        "cells_in_original_file": len(total), "cells_in_frozen_target_scope": len(idx),
        "additional_QC_removed": 0, "additional_QC_retained": len(idx), "retained_percent": 100.,
        "would_fail_skill_defaults_diagnostic_only": int(((genes[idx] < 200) | (pct[idx] > 15)).sum()),
        "scope_exclusions_are_historical_donor_primary_state_eligibility_not_new_QC": True,
    }
    json_out(qc / "QC_PARAMETERS_AND_SUMMARY.json", qc_params)
    (qc / "QC_SUMMARY.md").write_text(
        f"# QC audit: historical cell set retained\n\nBefore additional QC: {len(idx):,}; removed: 0; retained: {len(idx):,} (100%).\n\n"
        "No new filtering or doublet detection. Raw-count metrics and annotated mitochondrial features were checked before normalization. "
        "The skill defaults are diagnostic references only; user-required historical author QC takes precedence. "
        "Pre-filter and post-filter cells are identical. Original author numerical thresholds were not inferred or invented.\n")
    log(f"QC audit complete: {len(idx):,} historical target cells retained (100%); no new filters.")
    raw = sp.csr_matrix((data, indices, ptr), shape=shape, copy=False)
    return raw, obs, total, feature_ids


def materialize(out, h5ad, pause_at_qc=False):
    protocol = verify_lock(out)
    target = pd.read_csv(out / "TARGET_DONORS.csv", dtype={"donor_id": str})
    quota = pd.read_csv(out / "DONOR_QUOTA_LOCK.csv", dtype={"donor_id": str})
    designs = pd.read_csv(out / "FOUR_ARM_DESIGN_LOCK.csv")
    table = pd.read_csv(Path(protocol["source_paths"]["table_s3"]))
    mapping = pd.read_csv(Path(protocol["source_paths"]["gene_mapping"]))
    if not np.array_equal(table.gene.to_numpy(), mapping.gene.to_numpy()):
        raise ValueError("Frozen S3 gene order mismatch")
    mapped = mapping.available_in_public_raw_counts.to_numpy(bool)
    gene_raw = mapping.loc[mapped, "raw_index"].to_numpy(int)
    raw, obs, full_totals, raw_ids = qc_and_load_raw(h5ad, target, out)
    if pause_at_qc:
        input("QC_REVIEW_PAUSE: inspect saved QC plots before normalization; press Enter to continue unchanged QC: ")
    lookup = {g: j for j, g in enumerate(raw_ids)}
    union = set(gene_raw)
    for mode in MODE_FILES:
        with np.load(protocol["source_paths"]["basis_" + mode], allow_pickle=True) as f:
            union.update(lookup[g] for g in f["features"].astype(str))
    union_index = np.asarray(sorted(union), dtype=np.int64)
    union_lookup = {g: j for j, g in enumerate(union_index)}
    gene_pos = np.asarray([union_lookup[g] for g in gene_raw])
    np.save(out / "FROZEN_UNION_RAW_GENE_INDICES.npy", union_index)
    genes = np.full((len(DATASETS), len(target), len(CELL_TYPES_S3), len(table)), np.nan, dtype=np.float32)
    qlookup = {(r.dataset_id, r.donor_id): int(r.selected_cells) for r in quota.itertuples()}
    target_u = {r.dataset_id: float(r.target_UMI_per_cell) for r in designs.itertuples()}
    realization, biology = [], []
    std = pd.read_csv(protocol["source_paths"]["module_reference"])
    if not np.array_equal(std.gene.to_numpy(), table.gene.to_numpy()):
        raise ValueError("Frozen module reference order mismatch")
    means, sds = std.pilot_cM_logCPM_mean.to_numpy(), std.pilot_cM_logCPM_sd.to_numpy()
    up_pan, up_mono = table.Module.eq("Up-Pan").to_numpy(), table.Module.eq("Up-Monocyte").to_numpy()
    for i, meta in target.iterrows():
        d = str(meta.donor_id)
        row_ids = np.flatnonzero((obs["donor_id"] == d) & (obs["disease_state"] == str(meta.primary_state)))
        order = np.asarray(sorted(row_ids.tolist(), key=lambda j: (stable_hash(f"{CELL_ORDER_SEED}|{d}|{obs['cell_id'][j]}"), str(obs["cell_id"][j]))), dtype=np.int64)
        block = raw[order, :].tocsr()
        # Identical historical sparse slicing and union order preserve the RNG stream.
        union_counts = block[:, union_index].tocsr()
        libraries = np.asarray(block.sum(axis=1)).ravel().astype(float)
        if not np.array_equal(libraries, full_totals[order]):
            raise ValueError("All-gene denominator differs from QC totals")
        del block
        for a, dataset in enumerate(DATASETS):
            n = len(order) if dataset == FULL else qlookup[dataset, d]
            available = float(libraries[:n].mean())
            u = None if dataset == FULL else target_u[dataset]
            p = 1. if u is None else min(1., u / available)
            seed = int((THINNING_SEED + stable_hash(f"{dataset}|{d}")) % (2**32 - 1))
            counts, thinned_library = thin_union(union_counts[:n].tocsr(), libraries[:n], p, seed)
            selected = order[:n]
            author, cov = obs["author_cell_type"][selected], obs["ct_cov"][selected]
            for c, cell_type in enumerate(CELL_TYPES_S3):
                genes[a, i, c, mapped] = pseudobulk_logcpm(counts, thinned_library, author == cell_type, gene_pos)
            z = (genes[a, i, CELL_TYPES_S3.index("cM"), :].astype(float) - means) / sds
            bio = meta.to_dict()
            bio.update(dataset_id=dataset, global_cells=n, cells_cM=int((author == "cM").sum()),
                fraction_T4_naive=float((cov == "T4_naive").mean()),
                fraction_CytoT_GZMHplus=float((cov == "CytoT_GZMH+").mean()), fraction_cM=float((author == "cM").mean()),
                module_Up_Pan=float(np.nanmean(z[up_pan])), module_Up_Monocyte=float(np.nanmean(z[up_mono])),
                achieved_mean_UMI=float(thinned_library.mean()), under_depth=bool(u is not None and available < u - 1e-8))
            biology.append(bio)
            realization.append({"dataset_id": dataset, "donor_id": d, "cells": n, "target_U": u,
                "under_cell_capacity": bool(dataset == PRIMARY and n < 1465), "full_mean_UMI_selected_cells": available,
                "thinning_probability": p, "achieved_mean_UMI": float(thinned_library.mean()),
                "under_depth": bio["under_depth"], "cells_T4_naive": int((cov == "T4_naive").sum()),
                "cells_CytoT_GZMHplus": int((cov == "CytoT_GZMH+").sum()), "cells_cM": bio["cells_cM"]})
        if (i + 1) % 10 == 0 or i + 1 == len(target):
            log(f"Five datasets including frozen replay: {i + 1}/{len(target)} donors")
    del raw
    gc.collect()
    np.savez_compressed(out / "DONOR_GENE_PSEUDOBULK_CHECKPOINT.npz", values=genes,
        datasets=np.asarray(DATASETS), donor_ids=target.donor_id.to_numpy(str), genes=table.gene.to_numpy(str),
        cell_types=np.asarray(CELL_TYPES_S3), mapped=mapped)
    pd.DataFrame(realization).to_csv(out / "DATASET_REALIZATION_BY_DONOR.csv", index=False)
    pd.DataFrame(biology).to_csv(out / "DONOR_BIOLOGY_SUMMARIES.csv", index=False)
    log("Materialization saved; verifying frozen Optimal/Full replay before comparisons.")


def sentinel_effects(bio, target):
    values = {}
    rows = []
    for dataset in DATASETS:
        values[dataset] = {}
        for endpoint, inputs in primary_biology_values(dataset, bio).items():
            fits, value = endpoint_estimate(endpoint, inputs, target)
            values[dataset][endpoint] = value
            rows.extend({"dataset_id": dataset, "endpoint_id": endpoint, **fit} for fit in fits)
    return values, pd.DataFrame(rows)


def analyze(out):
    protocol = verify_lock(out)
    if (out / "COMPARISON_SUMMARY.json").exists():
        raise FileExistsError("Completed comparison cannot be overwritten")
    target = pd.read_csv(out / "TARGET_DONORS.csv", dtype={"donor_id": str})
    entries = pd.read_csv(out / "EVALUATION_UNIVERSE_LOCK.csv")
    panel = entries.in_primary_panel.to_numpy(bool)
    bio_frame = pd.read_csv(out / "DONOR_BIOLOGY_SUMMARIES.csv", dtype={"donor_id": str})
    bio = {d: bio_frame.loc[bio_frame.dataset_id.eq(d)].sort_values("donor_id").reset_index(drop=True) for d in DATASETS}
    with np.load(out / "DONOR_GENE_PSEUDOBULK_CHECKPOINT.npz", allow_pickle=False) as f:
        genes, mapped = f["values"], f["mapped"]
        if not np.array_equal(f["datasets"], DATASETS) or not np.array_equal(f["donor_ids"], target.donor_id.to_numpy(str)):
            raise ValueError("Saved donor/dataset order mismatch")
        gene_lookup = {g: j for j, g in enumerate(f["genes"])}
    weights = [bio[d].global_cells.to_numpy(float) for d in DATASETS]
    effects, ps = [], []
    for a, d in enumerate(DATASETS):
        effect, p = effect_vectors(genes[a], weights[a], target, entries, mapped, gene_lookup)
        effects.append(effect); ps.append(p)
    effects, ps = np.asarray(effects), np.asarray(ps)
    # Mandatory replay gate against immutable original results.
    old_effects = pd.read_csv(protocol["source_paths"]["old_effects"])
    replay = []
    for a, dataset, prefix in [(0, PRIMARY, "selected"), (4, FULL, "full")]:
        for name, current, previous in [("effect", effects[a], old_effects[prefix + "_effect"].to_numpy()),
                                        ("pvalue", ps[a], old_effects[prefix + "_p"].to_numpy())]:
            np.testing.assert_allclose(current, previous, rtol=1e-6, atol=1e-7, equal_nan=True)
            replay.append({"dataset_id": dataset, "check": name, "max_abs_difference": float(np.nanmax(np.abs(current - previous)))})
    old_bio = pd.read_csv(protocol["source_paths"]["old_biology"], dtype={"donor_id": str})
    bio_columns = ["global_cells", "cells_cM", "fraction_T4_naive", "fraction_CytoT_GZMHplus", "fraction_cM", "module_Up_Pan", "module_Up_Monocyte", "achieved_mean_UMI"]
    for d in (PRIMARY, FULL):
        previous = old_bio.loc[old_bio.dataset_id.eq(d)].sort_values("donor_id").reset_index(drop=True)
        np.testing.assert_array_equal(previous.donor_id, bio[d].donor_id)
        np.testing.assert_allclose(bio[d][bio_columns], previous[bio_columns], atol=1e-6, rtol=1e-8, equal_nan=True)
        replay.append({"dataset_id": d, "check": "donor_biology", "max_abs_difference": float(np.nanmax(np.abs(bio[d][bio_columns].to_numpy() - previous[bio_columns].to_numpy())))})
    sentinel, sentinel_table = sentinel_effects(bio, target)
    old_sentinels = pd.read_csv(protocol["source_paths"]["old_sentinels"])
    for d in (PRIMARY, FULL):
        for ep in EXPECTED:
            previous = old_sentinels.loc[old_sentinels.dataset_id.eq(d) & old_sentinels.endpoint_id.eq(ep) & old_sentinels.stratum.str.startswith("meta_"), "estimate"].iloc[0]
            np.testing.assert_allclose(sentinel[d][ep], previous, rtol=1e-6, atol=1e-7, equal_nan=True)
    pd.DataFrame(replay).to_csv(out / "HISTORICAL_REPLAY_AUDIT.csv", index=False)
    log("HISTORICAL REPLAY PASS: original Optimal and Full effects, p-values, donor biology and all 7 sentinels reproduced.")
    point = []
    effect_rows = []
    for a, d in enumerate(DATASETS):
        point.append({"dataset_id": d, **panel_metrics(effects[a], ps[a], effects[4], ps[4], panel)})
        frame = entries.copy()
        frame["dataset_id"], frame["estimate"], frame["p"] = d, effects[a], ps[a]
        effect_rows.append(frame)
    pd.DataFrame(point).to_csv(out / "POINT_METRICS.csv", index=False)
    pd.concat(effect_rows, ignore_index=True).to_csv(out / "GENE_EFFECTS_ALL_ARMS.csv", index=False)
    sentinel_table.to_csv(out / "BIOLOGICAL_SENTINEL_EFFECTS.csv", index=False)
    boot = np.full((BOOTSTRAPS, len(ARMS)), np.nan)
    sent_boot = np.full((BOOTSTRAPS, len(DATASETS), len(EXPECTED)), np.nan)
    draw_ids = []
    for b, index in enumerate(stratified_indices(target, BOOTSTRAPS, BOOTSTRAP_SEED)):
        draw_ids.append(index)
        frame = target.iloc[index].reset_index(drop=True)
        fit = [effect_vectors(genes[a, index], weights[a][index], frame, entries, mapped, gene_lookup, with_p=False)[0] for a in range(len(DATASETS))]
        values = [strict_nrmse(fit[a], fit[4], panel) for a in range(len(ARMS))]
        if np.isfinite(values).all():
            boot[b] = values
        sub_bio = {d: bio[d].iloc[index].reset_index(drop=True) for d in DATASETS}
        for a, d in enumerate(DATASETS):
            for e, (ep, inputs) in enumerate(primary_biology_values(d, sub_bio).items()):
                try:
                    _, sent_boot[b, a, e] = endpoint_estimate(ep, inputs, frame)
                except (ValueError, RuntimeError, np.linalg.LinAlgError):
                    pass  # Explicit missing bootstrap estimate, never replaced by a favorable value.
        if (b + 1) % 50 == 0:
            log(f"Paired donor bootstrap: {b + 1}/{BOOTSTRAPS}; complete primary draws={np.isfinite(boot[:b+1]).all(axis=1).sum()}")
    np.savez_compressed(out / "PAIRED_DONOR_BOOTSTRAP.npz", indices=np.asarray(draw_ids), NRMSE=boot,
        sentinel_effects=sent_boot, datasets=np.asarray(DATASETS), endpoints=np.asarray(list(EXPECTED)))
    complete = np.isfinite(boot).all(axis=1)
    enough = int(complete.sum()) >= protocol["minimum_complete_draws_for_CI"]
    contrasts = []
    for a in range(1, len(ARMS)):
        delta = boot[complete, 0] - boot[complete, a]
        q = np.quantile(delta, [.025, .975, .05 / (2 * 3), 1 - .05 / (2 * 3)]) if enough else [np.nan] * 4
        contrasts.append({"contrast": "Optimal_minus_" + ARMS[a],
            "point_NRMSE_difference": point[0]["NRMSE_fixed_full_panel"] - point[a]["NRMSE_fixed_full_panel"],
            "complete_shared_bootstraps": int(complete.sum()), "CI95_low": q[0], "CI95_high": q[1],
            "familywise95_Bonferroni_low": q[2], "familywise95_Bonferroni_high": q[3],
            "negative_favors_Optimal": True,
            "Optimal_lower_error_with_adjusted_CI": bool(enough and q[3] < 0),
            "comparator_lower_error_with_adjusted_CI": bool(enough and q[2] > 0)})
    pd.DataFrame(contrasts).to_csv(out / "PRIMARY_NRMSE_PAIRED_CONTRASTS.csv", index=False)
    sent_summary = []
    for a, d in enumerate(ARMS):
        for e, ep in enumerate(EXPECTED):
            delta = sent_boot[:, a, e] - sent_boot[:, 4, e]
            valid = np.isfinite(delta)
            q = np.quantile(delta[valid], [.025, .975]) if valid.sum() >= 950 else [np.nan] * 2
            estimate, reference = sentinel[d][ep], sentinel[FULL][ep]
            sent_summary.append({"dataset_id": d, "endpoint_id": ep, "estimate": estimate, "full_estimate": reference,
                "difference_from_Full": estimate - reference, "expected_direction": EXPECTED[ep],
                "expected_direction_retained": bool(np.isfinite(estimate) and ((estimate > 0) if EXPECTED[ep] == "positive" else (estimate < 0))),
                "valid_paired_bootstraps": int(valid.sum()), "difference_CI95_low": q[0], "difference_CI95_high": q[1]})
    pd.DataFrame(sent_summary).to_csv(out / "SENTINEL_PRESERVATION_WITH_CI.csv", index=False)
    realization = pd.read_csv(out / "DATASET_REALIZATION_BY_DONOR.csv")
    resource_summary = []
    design = pd.read_csv(out / "FOUR_ARM_DESIGN_LOCK.csv").set_index("dataset_id")
    for d in ARMS:
        r = realization.loc[realization.dataset_id.eq(d)]
        resource_summary.append({"dataset_id": d, "donors": len(r), "actual_selected_cells": int(r.cells.sum()),
            "under_cell_capacity_donors": int(r.under_cell_capacity.sum()), "under_depth_donors": int(r.under_depth.sum()),
            "achieved_cell_weighted_UMI": float(np.average(r.achieved_mean_UMI, weights=r.cells)),
            "planned_raw_read_budget": protocol["planned_budget_raw_GEX_read_pairs"],
            "capacity_only_planned_raw_read_pairs": float(r.cells.sum() * design.loc[d, "target_reads_per_cell"]),
            "actual_raw_read_cost_measured": False})
    pd.DataFrame(resource_summary).to_csv(out / "RESOURCE_REALIZATION_SUMMARY.csv", index=False)
    summary = {"status": "FOUR_ARM_COMPARISON_COMPLETE", "original_Optimal_reoptimized": False,
        "original_outputs_unchanged": True, "historical_replay_passed": True, "donors": 256,
        "primary_full_panel_entries": int(panel.sum()), "complete_shared_bootstraps": int(complete.sum()),
        "primary_CI_reportable": enough, "independent_validation": False,
        "new_comparator_datasets": 3, "cell_sampling_realizations": 1,
        "point_metrics": point, "primary_contrasts": contrasts,
        "scope": "relative preservation versus three more cell-rich allocations at same nominal reads budget; not proof of global optimality"}
    verify_lock(out)
    json_out(out / "COMPARISON_SUMMARY.json", summary)
    report(out, summary, sent_summary, resource_summary)
    log("FOUR-ARM COMPARISON COMPLETE; original source hashes still match.")


def report(out, summary, sentinels, resources):
    labels = {PRIMARY: "原 Optimal", ARMS[1]: "中间档 1", ARMS[2]: "中间档 2", ARMS[3]: "细胞数最大", FULL: "Full 参考"}
    points = summary["point_metrics"]
    lines = ["# SLE 四组同计划预算补充比较", "",
        "新增对照评价完成；原 Optimal 未重新优化，原结果和原图未修改。", "",
        "## 冻结与复现", "",
        "沿用原 256 位 donor，四组目标参数来自 output194；删除高深度组，不使用 233 位筛选方案。",
        "在计算新增结果前锁定 PROTOCOL_LOCK.json。它是原实验完成后的新增比较方案，不追称为原实验预注册。",
        "为了 donor bootstrap 重建了缺少的 pseudobulk 汇总，并通过旧 Optimal/Full 的效应、p 值、donor 生物量和 7 项终点复现检查。", "",
        "## 主指标", "",
        f"固定 Full 可估计的 {summary['primary_full_panel_entries']} 个 Table S3 基因×细胞类型×祖源效应。NRMSE = sqrt(sum((beta_design-beta_Full)^2)/sum(beta_Full^2))，越低越好。",
        "Full 是研究内参照，不是独立生物真值。任何固定面板效应缺失都会使主 NRMSE 无法估计，不按方法删除困难项。", "",
        "| 设计 | NRMSE ↓ | 效应相关性 | 面板缺失项 | 7 项预期方向保留 |",
        "|---|---:|---:|---:|---:|"]
    for row in points:
        d = row["dataset_id"]
        directions = sum(r["expected_direction_retained"] for r in sentinels if r["dataset_id"] == d)
        lines.append(f"| {labels[d]} | {row['NRMSE_fixed_full_panel']:.6f} | {row['effect_Pearson_paired_available']:.6f} | {row['missing_fixed_panel_entries']} | {directions}/7 |" if d != FULL else
                     f"| {labels[d]} | 0（参照定义） | 1（参照定义） | 0 | — |")
    lines += ["", "## 配对 donor 不确定性", "",
        f"1,000 次 donor bootstrap，按疾病×祖源分层；四组与 Full 每次使用同一抽样索引。完整共同重复 {summary['complete_shared_bootstraps']}/1000。",
        "每次重新计算疾病效应及 Full 参照。下面差值为 NRMSE_Optimal − NRMSE_对照，负值有利于 Optimal。",
        "同时报告普通 95% 区间，以及针对三个主对比的 Bonferroni 校正区间（每个区间置信水平 98.3333%）。", "",
        "| 对照 | NRMSE 差值 | 普通 95% CI | 三对比校正区间 |",
        "|---|---:|---|---|"]
    for row, d in zip(summary["primary_contrasts"], ARMS[1:]):
        lines.append(f"| {labels[d]} | {row['point_NRMSE_difference']:.6f} | [{row['CI95_low']:.6f}, {row['CI95_high']:.6f}] | [{row['familywise95_Bonferroni_low']:.6f}, {row['familywise95_Bonferroni_high']:.6f}] |")
    lines += ["", "## 资源实现程度", "",
        "| 设计 | 实际所选细胞 | 细胞不足 donor | UMI 深度不足 donor | 实现的细胞加权平均 UMI |",
        "|---|---:|---:|---:|---:|"]
    for row in resources:
        lines.append(f"| {labels[row['dataset_id']]} | {row['actual_selected_cells']:,} | {row['under_cell_capacity_donors']} | {row['under_depth_donors']} | {row['achieved_cell_weighted_UMI']:.3f} |")
    lines += ["", "这里比较的是同计划 raw GEX read-pair 预算，不是实测同 FASTQ 用量或同货币成本。原 Optimal 的细胞容量缺口约占计划细胞数 0.46%；深度不足也保留并报告。",
        "四组使用相同 donor、相同作者 QC 与细胞标签、全基因归一化分母、统计模型和评价集合。对照与原 Optimal 的 donor 配额规则在资源锁表中明确记录。", "",
        "## 解释边界", "",
        "- 这检验原固定设计相对三个更多细胞、更低深度配置的表现，不检验全部可能设计，也不重新定义 Optimal。",
        "- 原 Optimal 的设计目标是满足 RI 约束后最小化预算，并不是直接最小化本次新增 NRMSE。",
        "- 若某个对照更好或差异不清楚，应如实报告；不能据此更改对照点、指标或删 donor。",
        "- 7 项 SLE 终点和 Table S3 面板内发现恢复是辅助证据；发现 precision/recall 不是全基因组生物真值准确率。",
        "- donor bootstrap 只度量一个固定细胞/UMI 抽样实现下的 donor 不确定性，不包含多次细胞抽样、reads–UMI 校准误差或独立验证。",
        "- 原 78 位 pilot donor 仍在队列内；本结果为同研究内回顾性保留评估。",
        "- QC 技能用于补充原始计数、基因数和线粒体比例的可审计记录；按用户要求未应用新的默认阈值，原细胞集合保留 100%。", "",
        "关键文件：`FOUR_ARM_DESIGN_LOCK.csv`、`POINT_METRICS.csv`、`PRIMARY_NRMSE_PAIRED_CONTRASTS.csv`、`SENTINEL_PRESERVATION_WITH_CI.csv`、`RESOURCE_REALIZATION_SUMMARY.csv`、`HISTORICAL_REPLAY_AUDIT.csv`。", ""]
    (out / "README_四组对照结果.md").write_text("\n".join(lines))
    fig, ax = plt.subplots(figsize=(7, 4))
    vals = [p["NRMSE_fixed_full_panel"] for p in points[:4]]
    ax.bar(np.arange(4), vals, color=["#3379a5", "#9ab8cd", "#aac8ba", "#d5b17a"])
    ax.set_xticks(np.arange(4), ["Frozen Optimal", "Intermediate 1", "Intermediate 2", "Cells max"])
    ax.set_ylabel("Disease-effect NRMSE vs Full (lower is better)")
    ax.set_title("Same nominal reads budget; original 256 donors")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "FOUR_ARM_NRMSE.png", dpi=180); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--h5ad", type=Path, default=DEFAULT_H5AD)
    parser.add_argument("--stage", choices=("all", "freeze", "materialize", "analyze"), default="all")
    parser.add_argument("--pause-at-qc", action="store_true")
    args = parser.parse_args()
    if args.stage in ("all", "freeze"):
        freeze(args.outdir, args.h5ad)
    if args.stage in ("all", "materialize"):
        materialize(args.outdir, args.h5ad, args.pause_at_qc)
    if args.stage in ("all", "analyze"):
        analyze(args.outdir)
    command = [sys.executable, str(Path(__file__).resolve()), "--outdir", "NEW_NONEXISTENT_OUTPUT_DIRECTORY", "--h5ad", str(args.h5ad.resolve())]
    (args.outdir / "REPRODUCE_COMMAND.txt").write_text(shlex.join(command) + "\n")
    files = sorted(p for p in args.outdir.rglob("*") if p.is_file() and p.name != "CHECKSUMS.sha256")
    (args.outdir / "CHECKSUMS.sha256").write_text("".join(f"{sha256(p)}  {p.relative_to(args.outdir)}\n" for p in files))


if __name__ == "__main__":
    main()
