#!/usr/bin/env python3
"""Supplemental 3x3 SLE threshold planning. Never modifies historical outputs."""
from __future__ import annotations

import argparse
import json
import math
import shutil
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from run_sle_isocost_resource_audit import ROOT, BASE, DEFAULT_H5AD
from run_sle_step6_dual_optimization import ContinuousRIEvaluator, MODE_FILES, LOCAL_MODES, U_MIN, U_MAX
from run_sle_reads_aware_planning import required_u, umi_to_reads
from run_sle_step9_one_time_validation import CELL_ORDER_SEED, THINNING_SEED, BOOTSTRAP_SEED, stable_hash, sha256
from run_sle_four_arm_comparison import json_out, log

PREVIOUS = ROOT / "scinfodesign/outputs/197b_sle_four_arm_comparison"
MANIFEST = ROOT / "scinfodesign/outputs/138_sle_step2_frozen_split/FROZEN_DONOR_ROLE_MANIFEST.csv"
DEFAULT_OUT = ROOT / "scinfodesign/outputs/200_sle_threshold_retention"
GLOBAL_LEVELS = (0.30, 0.50, 0.75)
LOCAL_LEVELS = (0.20, 0.40, 0.60)
REPEATS = 3


def evaluator():
    return ContinuousRIEvaluator(MANIFEST, BASE / "step3_reference", BASE / "step4_depth_law",
                                 BASE / "step5_disease_mi", "all_eligible")


def source_paths():
    paths = {"manifest": MANIFEST, "original_design": BASE / "planning/READS_AWARE_OPTIMUM.json",
             "target": BASE / "planning/TARGET_DONORS.csv",
             "step5_summary": BASE / "step5_disease_mi/STEP5_SUMMARY.json",
             "q_parameters": BASE / "step4_depth_law/Q_MODEL_PARAMETERS.csv",
             "pilot_support": BASE / "step5_disease_mi/PILOT_DONOR_CELL_SUPPORT.csv",
             "pilot_summaries": BASE / "step5_disease_mi/PILOT_DONOR_FACTOR_SUMMARIES.csv",
             "old_factors": BASE / "evaluation/VALIDATION_FACTOR_SUMMARIES.npz",
             "old_biology": BASE / "evaluation/DONOR_BIOLOGY_SUMMARIES.csv",
             "old_RI": BASE / "evaluation/PREDICTED_OBSERVED_RI.csv",
             "old_genes": PREVIOUS / "DONOR_GENE_PSEUDOBULK_CHECKPOINT.npz",
             "old_panel": PREVIOUS / "EVALUATION_UNIVERSE_LOCK.csv",
             "old_mapping": BASE / "evaluation/FROZEN_S3_GENE_AVAILABILITY.csv",
             "old_union": PREVIOUS / "FROZEN_UNION_RAW_GENE_INDICES.npy",
             "module_reference": BASE / "evaluation/PILOT_FROZEN_MODULE_STANDARDIZATION.csv",
             "table_s3": ROOT / "scinfodesign/outputs/147_sle_step8_v2_descriptive_validation_protocol/FROZEN_ORIGINAL_TABLE_S3_DE_MODULES.csv"}
    for mode, filename in MODE_FILES.items():
        paths["basis_" + mode] = BASE / "step3_reference" / filename
        paths["contract_" + mode] = BASE / "step5_disease_mi" / f"DISEASE_MI_CONTRACT_{mode.upper()}.npz"
    for p in sorted((PREVIOUS / "qc").iterdir()):
        if p.is_file():
            paths["original_qc_" + p.name] = p
    for name in ("run_sle_threshold_plan.py", "run_sle_step6_dual_optimization.py",
                 "run_sle_reads_aware_planning.py", "run_sle_step9_one_time_validation.py",
                 "sle_step9_validation_core.py", "sle_step9_validation_analysis.py", "sle_four_arm_core.py"):
        paths["code_" + name] = ROOT / "scinfodesign/scripts" / name
    return paths


def freeze(out):
    if out.exists():
        raise FileExistsError("Use a new, nonexistent supplemental output directory")
    paths = source_paths()
    old = json.loads(paths["original_design"].read_text())
    old_qc = json.loads((PREVIOUS / "qc/QC_PARAMETERS_AND_SUMMARY.json").read_text())
    assert old_qc["additional_QC_retained"] == 1208030 and old_qc["additional_QC_removed"] == 0
    protocol = {
        "version": "SLE_THRESHOLD_RETENTION_SUPPLEMENT_V1", "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "new exploratory retrospective supplement; not independent validation or original preregistration",
        "primary_question": "How much major disease-related information and original biological effects remain when resource requirements are relaxed?",
        "global_thresholds": GLOBAL_LEVELS, "each_local_thresholds": LOCAL_LEVELS,
        "local_rule": "each of the original three local classes must separately meet the common threshold",
        "objective": "minimize 256*S*R, nominal raw GEX read pairs; no monetary or measured FASTQ equality claim",
        "threshold_normalization": "frozen modeled I(S,U)/I_infinity, separately by mode",
        "frozen_model_and_original_Optimal_unchanged": True,
        "new_design_optimization_authorized_only_for_nine_threshold_pairs": True,
        "original_thresholds": [0.75, 0.60], "original_design": old["selected_design"],
        "central_bridge": old["central_bridge"], "trusted_UMI_range": [U_MIN, U_MAX],
        "donors": 256, "pilot_donors_included": 78,
        "cell_quota_rule": "same uniform target S per donor as original; use min(S, available), no redistribution or donor removal",
        "capacity_and_depth_shortfalls": "retain, flag and quantify; never upsample counts; not exact target attainment",
        "QC": "reuse audited original author-QC universe, human mitochondrial annotation and per-cell raw metrics; no new filtering or doublets",
        "sampling_repeats": REPEATS, "cell_order_seeds": [CELL_ORDER_SEED + 100000 * r for r in range(REPEATS)],
        "cell_order": "same hash-ranked donor cell prefix for all designs within a repeat; without replacement; not stratified by cell type",
        "thinning_seed_base": THINNING_SEED, "thinning": "binomial UMI thinning including all-gene denominators; not FASTQ reads thinning",
        "duplicate_design_rule": "same integer S and U within 1e-5 share one canonical realization and all evaluation outputs",
        "baseline_repeat0": "must reproduce historical Optimal and Full; original artifacts remain untouched",
        "primary_reporting": ["global and each local empirical information-proxy retention relative to Full with uncertainty",
                              "seven frozen sentinel effects, paired differences from Full, and expected directions",
                              "fixed 1001-entry Full-defined disease-effect NRMSE and missingness"],
        "information_estimators": "historical regularized multivariate covariance plug-in with frozen pilot ridge/shrinkage; fixed pilot disease-score AUC as complementary diagnostic",
        "RI_interpretation": "report I itself, I/I_infinity and I/I_Full separately; ratio >1 is not evidence of information gain; plug-in bias is not removed by bootstrap",
        "no_new_success_margin": "no arbitrary retention cutoff or noninferiority claim; report continuous retention, effect sizes and uncertainty",
        "gene_panel_missingness": "any missing effect invalidates strict fixed-panel NRMSE; report coverage and available-panel results separately",
        "gene_and_sentinel_donor_weights": "new threshold comparisons hold Full donor cell-count weights fixed across designs; original arm-specific weighting retained as explicitly secondary sensitivity",
        "bootstrap": {"repeats": 1000, "seed": BOOTSTRAP_SEED, "unit": "donor, paired and stratified by disease x ancestry",
                      "uncertainty": "within each of three cell/thinning repeats; same donor indices for every design and Full; cell-repeat variation reported separately",
                      "intervals": "descriptive pointwise 95% percentile intervals; not simultaneous tests across all endpoints",
                      "minimum_valid_fraction": 0.95},
        "source_paths": {k: str(v) for k,v in paths.items()},
        "source_sha256": {k: sha256(v) for k,v in paths.items()},
        "h5ad_path": str(DEFAULT_H5AD),
        "h5ad_expected_sha256": json.loads((BASE / "evaluation/STEP9_EXECUTION_LOCK.json").read_text())["input_checksums"]["h5ad"],
    }
    out.mkdir(parents=True)
    json_out(out / "PROTOCOL_LOCK.json", protocol)
    shutil.copy2(paths["target"], out / "TARGET_DONORS.csv")
    shutil.copy2(paths["old_panel"], out / "EVALUATION_UNIVERSE_LOCK.csv")
    shutil.copytree(PREVIOUS / "qc", out / "qc")
    json_out(out / "qc/QC_REUSE_AUDIT.json", {
        "date_utc": datetime.now(timezone.utc).isoformat(), "source": str(PREVIOUS / "qc"),
        "review": "global tails/relationships and donor q05/median/q95 plots visually reviewed before new normalization",
        "before": 1208030, "removed": 0, "retained": 1208030, "retained_percent": 100,
        "reason": "same raw source and user-required unchanged historical cell universe; skill defaults not newly applied",
        "h5ad_integrity_gate": "raw file SHA256 must match historical hash before materialization"})
    (out / "source_snapshot").mkdir()
    for k,p in paths.items():
        if k.startswith("code_"):
            shutil.copy2(p, out / "source_snapshot" / p.name)
    return protocol


def verify(out):
    protocol = json.loads((out / "PROTOCOL_LOCK.json").read_text())
    for k,p in protocol["source_paths"].items():
        if sha256(Path(p)) != protocol["source_sha256"][k]:
            raise ValueError(f"Frozen source changed: {k}")
    return protocol


def exact_grid(ev, old, bridge):
    """Exhaustive integer-S audit with a provable cost-derived upper bound.

    For feasible designs R >= R(asymptotic minimum U). Any S greater than
    incumbent_cost/R_lower cannot improve the incumbent. Each S uses the
    smallest U satisfying all four original constraints.
    """
    uinf, k = bridge["u_infinity"], bridge["k_half_reads_per_cell"]
    rfun = lambda u: float(umi_to_reads(u, uinf, k))
    original_cost = old["S_cells_per_donor"] * old["R_raw_GEX_read_pairs_per_cell"]
    @lru_cache(maxsize=None)
    def req(mode, s, tau):
        return required_u(ev, mode, float(s), tau)
    result, audit = [], []
    for g in GLOBAL_LEVELS:
        for l in LOCAL_LEVELS:
            targets = {"global": g, **{m:l for m in LOCAL_MODES}}
            lower_us = []
            for m,t in targets.items():
                if ev.asymptotic_ri(m,U_MAX) < t:
                    raise ValueError("Unexpected infeasible relaxed threshold")
                lower_us.append(U_MIN if ev.asymptotic_ri(m,U_MIN) >= t else
                    brentq(lambda u: ev.asymptotic_ri(m,u)-t,U_MIN,U_MAX))
            r_lower = rfun(max(lower_us))
            best = (original_cost, int(old["S_cells_per_donor"]), float(old["U_UMI_per_cell"]))
            s = 1
            while s <= int(math.ceil(best[0]/r_lower)):
                requirements = {m:req(m,s,t) for m,t in targets.items()}
                u = max(requirements.values())
                if np.isfinite(u):
                    cost = s*rfun(u)
                    audit.append({"tau_G":g,"tau_L":l,"S":s,"U":u,"reads_per_donor":cost})
                    best = min(best,(cost,s,u))
                s += 1
            cost,sbest,u = best
            pred = ev.ri_vector(sbest,u)
            assert all(pred[m] >= t-2e-7 for m,t in targets.items())
            assert cost <= original_cost*(1+1e-8)
            if sbest == int(old["S_cells_per_donor"]) and abs(u-old["U_UMI_per_cell"]) < 1e-5:
                u=float(old["U_UMI_per_cell"]); cost=original_cost
            row={"threshold_id":f"G{g:.2f}_L{l:.2f}","tau_G":g,"tau_L":l,
                 "S_cells_per_donor":sbest,"U_UMI_per_cell":u,"R_read_pairs_per_cell":rfun(u),
                 "planned_read_pairs":256*cost,"budget_fraction_of_original":cost/original_cost,
                 "at_trusted_depth_floor":abs(u-U_MIN)<1e-5,
                 "integer_S_audited_through":s-1,"asymptotic_R_lower_bound":r_lower,
                 **{"predicted_RI_"+m:v for m,v in pred.items()}}
            row["active_constraints"]=";".join(m for m,t in targets.items() if abs(pred[m]-t)<2e-5)
            result.append(row)
            log(f"PLANNED {row['threshold_id']}: S={sbest}, U={u:.6f}, budget={cost/original_cost:.4%}")
    frame=pd.DataFrame(result)
    canonical=[]
    for r in frame.itertuples():
        found=next((c for c in canonical if c["S"]==r.S_cells_per_donor and abs(c["U"]-r.U_UMI_per_cell)<1e-5),None)
        if found is None:
            historical=r.S_cells_per_donor==old["S_cells_per_donor"] and abs(r.U_UMI_per_cell-old["U_UMI_per_cell"])<1e-5
            found={"S":r.S_cells_per_donor,"U":r.U_UMI_per_cell,
                   "dataset_id":"D_PRIMARY_SELECTED" if historical else f"T_S{r.S_cells_per_donor}_U{r.U_UMI_per_cell:.6f}"}
            canonical.append(found)
        frame.loc[r.Index,"dataset_id"]=found["dataset_id"]
    baseline=frame[(frame.tau_G==.75)&(frame.tau_L==.6)].iloc[0]
    assert baseline.dataset_id=="D_PRIMARY_SELECTED", "Original optimizer replay must pass"
    return frame,pd.DataFrame(audit)


def preflight(out, designs, protocol):
    target=pd.read_csv(out/"TARGET_DONORS.csv",dtype={"donor_id":str})
    with np.load(out/"qc/PRE_FILTER_CELL_METRICS.npz",allow_pickle=False) as z:
        donors=z["donor_ids"].astype(str); cells=z["cell_ids"].astype(str); totals=z["total_counts"]
    rows=[]
    for rep in range(REPEATS):
        seed=protocol["cell_order_seeds"][rep]
        for meta in target.itertuples(index=False):
            indices=np.flatnonzero(donors==meta.donor_id)
            order=np.asarray(sorted(indices,key=lambda j:(stable_hash(f"{seed}|{meta.donor_id}|{cells[j]}"),cells[j])),int)
            for r in designs.drop_duplicates("dataset_id").itertuples(index=False):
                take=min(int(r.S_cells_per_donor),len(order)); available=float(totals[order[:take]].mean())
                rows.append({"dataset_id":r.dataset_id,"repeat":rep,"donor_id":meta.donor_id,
                             "disease":meta.disease,"ancestry":meta.ancestry,"planned_cells":r.S_cells_per_donor,
                             "available_cells":len(order),"selected_cells":take,"target_U":r.U_UMI_per_cell,
                             "available_mean_UMI_selected":available,"expected_achieved_UMI":min(available,r.U_UMI_per_cell),
                             "under_cell_capacity":take<r.S_cells_per_donor,"under_depth":available<r.U_UMI_per_cell-1e-8})
    resource=pd.DataFrame(rows)
    resource.to_csv(out/"DONOR_RESOURCE_PREFLIGHT.csv",index=False)
    summaries=[]
    for (d,r),f in resource.groupby(["dataset_id","repeat"],sort=False):
        summaries.append({"dataset_id":d,"repeat":r,"donors":len(f),"selected_cells":int(f.selected_cells.sum()),
                          "under_cell_capacity_donors":int(f.under_cell_capacity.sum()),"under_depth_donors":int(f.under_depth.sum()),
                          "expected_cell_weighted_UMI":float(np.average(f.expected_achieved_UMI,weights=f.selected_cells)),
                          "exact_nominal_targets_available":not bool(f.under_cell_capacity.any() or f.under_depth.any())})
    pd.DataFrame(summaries).to_csv(out/"RESOURCE_PREFLIGHT_SUMMARY.csv",index=False)
    resource.groupby(["dataset_id","repeat","disease","ancestry"]).agg(
        donors=("donor_id","size"),under_cells=("under_cell_capacity","sum"),under_depth=("under_depth","sum")
        ).reset_index().to_csv(out/"RESOURCE_PREFLIGHT_BY_STRATUM.csv",index=False)
    return pd.DataFrame(summaries)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--outdir",type=Path,default=DEFAULT_OUT)
    args=parser.parse_args(); protocol=freeze(args.outdir)
    log("Protocol and unchanged QC frozen; building original 256-donor RMT evaluator")
    ev=evaluator()
    ceilings=pd.DataFrame([{"mode":m,"U_max":U_MAX,"asymptotic_S_RI_ceiling":ev.asymptotic_ri(m,U_MAX)} for m in MODE_FILES])
    ceilings.to_csv(args.outdir/"MODEL_CEILINGS.csv",index=False)
    designs,audit=exact_grid(ev,protocol["original_design"],protocol["central_bridge"])
    designs.to_csv(args.outdir/"THRESHOLD_DESIGNS.csv",index=False)
    audit.to_csv(args.outdir/"INTEGER_S_OPTIMUM_AUDIT.csv",index=False)
    summary=preflight(args.outdir,designs,protocol)
    json_out(args.outdir/"PLANNING_STATUS.json",{"status":"PLANNED_WITH_RESOURCE_SHORTFALLS_REPORTED",
             "threshold_combinations":len(designs),"distinct_designs":designs.dataset_id.nunique(),
             "original_Optimal_reproduced":True,"no_new_outcomes_computed":True})
    locks=["PROTOCOL_LOCK.json","TARGET_DONORS.csv","EVALUATION_UNIVERSE_LOCK.csv","THRESHOLD_DESIGNS.csv","DONOR_RESOURCE_PREFLIGHT.csv"]
    json_out(args.outdir/"PLANNING_LOCK_CHECKSUMS.json",{name:sha256(args.outdir/name) for name in locks})
    log(summary.to_string(index=False))


if __name__=="__main__":
    main()
