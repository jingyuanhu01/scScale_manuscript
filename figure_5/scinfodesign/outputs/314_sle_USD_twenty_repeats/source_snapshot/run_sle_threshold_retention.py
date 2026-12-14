#!/usr/bin/env python3
"""Materialize and evaluate the frozen nine-threshold supplemental SLE study."""
from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

from run_sle_threshold_plan import DEFAULT_OUT, PREVIOUS, BASE, MANIFEST, REPEATS, evaluator, verify
from run_sle_isocost_resource_audit import read_obs_column
from run_sle_four_arm_comparison import json_out, log
from run_sle_step5_disease_mi import MODE_FILES, MODE_LABELS
from run_sle_step6_dual_optimization import U_MIN, U_MAX
from run_sle_step9_one_time_validation import (
    CELL_TYPES_S3, THINNING_SEED, BOOTSTRAP_SEED, SLE, sha256, stable_hash,
    thin_union, project_mean, pseudobulk_logcpm, nuisance_raw, information_from_rho)
from sle_step9_validation_core import reconstruct_pilot_models, disease_coordinates, fixed_disease_score, multivariate_plugin_rho
from sle_step9_validation_analysis import PRIMARY, FULL, EXPECTED, stratified_indices, primary_biology_values, endpoint_estimate
from sle_four_arm_core import effect_vectors, panel_metrics, strict_nrmse

BOOTSTRAPS = 1000
MODES = list(MODE_FILES)
ENDPOINTS = list(EXPECTED)


def checked_protocol(out):
    protocol=verify(out)
    for name,digest in json.loads((out/"PLANNING_LOCK_CHECKSUMS.json").read_text()).items():
        if sha256(out/name)!=digest:
            raise ValueError(f"Planning lock changed: {name}")
    return protocol


def freeze_execution(out):
    path=out/"EXECUTION_LOCK.json"
    if path.exists():
        raise FileExistsError("Materialization already started; do not overwrite checkpoints")
    script=Path(__file__).resolve()
    test=script.parents[1]/"tests/test_sle_threshold_retention.py"
    json_out(path,{"locked_at_utc":datetime.now(timezone.utc).isoformat(),
                  "script":str(script),"script_sha256":sha256(script),
                  "tests":str(test),"tests_sha256":sha256(test),
                  "cell_repeats":REPEATS,"donor_bootstraps_per_cell_repeat":BOOTSTRAPS})
    shutil.copy2(script,out/"source_snapshot"/script.name)
    shutil.copy2(test,out/"source_snapshot"/test.name)


def verify_execution(out):
    lock=json.loads((out/"EXECUTION_LOCK.json").read_text())
    for key in ("script","tests"):
        if sha256(Path(lock[key]))!=lock[key+"_sha256"]:
            raise ValueError(f"Execution source changed: {key}")


def load_raw_and_obs(protocol, out):
    path=Path(protocol["h5ad_path"])
    log("Checking complete raw H5AD SHA256 before reusing prior per-cell QC")
    actual=sha256(path)
    if actual!=protocol["h5ad_expected_sha256"]:
        raise ValueError("Raw data changed; cannot reuse prior QC")
    json_out(out/"qc/RAW_SOURCE_INTEGRITY.json",{"path":str(path),"sha256":actual,"matches_historical_raw":True})
    with h5py.File(path,"r") as f:
        obs={}
        for name in ("donor_id","disease_state","author_cell_type","ct_cov"):
            node=f["obs"][name]
            if name in ("author_cell_type","ct_cov") and isinstance(node,h5py.Group):
                codes=node["codes"][:]
                cats=np.asarray([v.decode() if isinstance(v,bytes) else str(v) for v in node["categories"][:]])
                obs[name]=np.where(codes>=0,cats[np.maximum(codes,0)],"nan")
            else:
                obs[name]=read_obs_column(f["obs"],name)
        obs["cell_id"]=read_obs_column(f["obs"],f["obs"].attrs["_index"])
        raw_ids=read_obs_column(f["raw/var"],f["raw/var"].attrs["_index"])
        node=f["raw/X"]; shape=tuple(int(v) for v in node.attrs["shape"])
        assert node.attrs["encoding-type"]=="csr_matrix" and shape[1]<2**31
        log("Loading immutable CSR counts with int32 feature indices (approximately 7.5 GiB)")
        data=np.empty(node["data"].shape,np.float32)
        indices=np.empty(node["indices"].shape,np.int32)
        node["data"].read_direct(data); node["indices"].read_direct(indices)
        ptr=node["indptr"][:]
    return sp.csr_matrix((data,indices,ptr),shape=shape,copy=False),obs,raw_ids


def nanmean_safe(x):
    valid=np.isfinite(x)
    return float(np.mean(x[valid])) if valid.any() else np.nan


def materialize(out):
    protocol=checked_protocol(out); freeze_execution(out)
    target=pd.read_csv(out/"TARGET_DONORS.csv",dtype={"donor_id":str}).sort_values("donor_id").reset_index(drop=True)
    designs=pd.read_csv(out/"THRESHOLD_DESIGNS.csv").drop_duplicates("dataset_id").reset_index(drop=True)
    datasets=designs.dataset_id.tolist()+[FULL]; di={d:i for i,d in enumerate(datasets)}
    assert PRIMARY in di and len(target)==256
    mapping=pd.read_csv(protocol["source_paths"]["old_mapping"])
    table=pd.read_csv(protocol["source_paths"]["table_s3"])
    np.testing.assert_array_equal(mapping.gene,table.gene)
    mapped=mapping.available_in_public_raw_counts.to_numpy(bool)
    gene_raw=mapping.loc[mapped,"raw_index"].to_numpy(int)
    union_index=np.load(protocol["source_paths"]["old_union"])
    union_lookup={v:j for j,v in enumerate(union_index)}
    gene_pos=np.asarray([union_lookup[v] for v in gene_raw])
    with np.load(protocol["source_paths"]["old_genes"],allow_pickle=False) as z:
        np.testing.assert_array_equal(z["donor_ids"].astype(str),target.donor_id)
        full_genes=z["values"][list(z["datasets"]).index(FULL)].copy()
        old_primary_genes=z["values"][list(z["datasets"]).index(PRIMARY)].copy()
    old_factors=np.load(protocol["source_paths"]["old_factors"],allow_pickle=True)
    np.testing.assert_array_equal(old_factors["donor_ids"].astype(str),target.donor_id)
    raw,obs,raw_ids=load_raw_and_obs(protocol,out)
    raw_lookup={g:j for j,g in enumerate(raw_ids)}
    q=pd.read_csv(protocol["source_paths"]["q_parameters"])
    q=q[q.downstream_eligible]
    bases={}
    means={}; cells={}; abundance={}
    for mode in MODES:
        with np.load(protocol["source_paths"]["basis_"+mode],allow_pickle=True) as z:
            ids=q.loc[q["mode"].eq(mode),"factor_id"].astype(str).to_numpy()
            positions=np.asarray([list(z["factor_ids"].astype(str)).index(i) for i in ids])
            bases[mode]={"mean":z["mean"].astype(float),"sd":z["sd"].astype(float),
                         "loadings":z["loadings"][:,positions].astype(float),
                         "pos":np.asarray([union_lookup[raw_lookup[g]] for g in z["features"].astype(str)])}
        means[mode]=np.full((REPEATS,len(datasets),len(target),len(ids)),np.nan)
        cells[mode]=np.zeros((REPEATS,len(datasets),len(target)),int)
        abundance[mode]=np.zeros_like(cells[mode],float)
        for rep in range(REPEATS):
            means[mode][rep,di[FULL]]=old_factors[f"{FULL}__{mode}__mean"]
            cells[mode][rep,di[FULL]]=old_factors[f"{FULL}__{mode}__cells"]
            abundance[mode][rep,di[FULL]]=old_factors[f"{FULL}__{mode}__abundance"]
    genes=np.full((REPEATS,len(datasets),len(target),len(CELL_TYPES_S3),len(table)),np.nan,np.float32)
    genes[:,di[FULL]]=full_genes
    std=pd.read_csv(protocol["source_paths"]["module_reference"])
    np.testing.assert_array_equal(std.gene,table.gene)
    module_mean=std.pilot_cM_logCPM_mean.to_numpy(); module_sd=std.pilot_cM_logCPM_sd.to_numpy()
    up_pan=table.Module.eq("Up-Pan").to_numpy(); up_mono=table.Module.eq("Up-Monocyte").to_numpy()
    preflight=pd.read_csv(out/"DONOR_RESOURCE_PREFLIGHT.csv",dtype={"donor_id":str}).set_index(["dataset_id","repeat","donor_id"])
    with np.load(out/"qc/PRE_FILTER_CELL_METRICS.npz",allow_pickle=False) as z:
        total=np.zeros(raw.shape[0],float); total[z["raw_row"]]=z["total_counts"]
    old_bio=pd.read_csv(protocol["source_paths"]["old_biology"],dtype={"donor_id":str})
    full_bio=old_bio[old_bio.dataset_id.eq(FULL)].sort_values("donor_id").reset_index(drop=True)
    biology=[dict(row,repeat=rep) for rep in range(REPEATS) for row in full_bio.to_dict("records")]
    realization=[]
    for i,meta in target.iterrows():
        donor=str(meta.donor_id)
        raw_rows=np.flatnonzero((obs["donor_id"]==donor)&(obs["disease_state"]==str(meta.primary_state)))
        assert len(raw_rows)==int(meta.n_primary_cells)
        for rep in range(REPEATS):
            seed=protocol["cell_order_seeds"][rep]
            order=np.asarray(sorted(raw_rows,key=lambda j:(stable_hash(f"{seed}|{donor}|{obs['cell_id'][j]}"),str(obs['cell_id'][j]))))
            block=raw[order,:].tocsr()
            lib=np.asarray(block.sum(axis=1)).ravel().astype(float)
            np.testing.assert_array_equal(lib,total[order])
            union=block[:,union_index].tocsr(); del block
            for design in designs.itertuples(index=False):
                d=design.dataset_id; a=di[d]; take=min(int(design.S_cells_per_donor),len(order))
                u=float(design.U_UMI_per_cell); available=float(lib[:take].mean()); p=min(1.,u/available)
                check=preflight.loc[(d,rep,donor)]
                assert take==int(check.selected_cells) and abs(available-check.available_mean_UMI_selected)<1e-6
                rng_id=d if rep==0 else f"{d}|cell_repeat={rep}"
                thin_seed=int((THINNING_SEED+stable_hash(f"{rng_id}|{donor}"))%(2**32-1))
                counts,thinned_lib=thin_union(union[:take].tocsr(),lib[:take],p,thin_seed)
                selected=order[:take]; author=obs["author_cell_type"][selected]; cov=obs["ct_cov"][selected]
                masks={"global":np.ones(take,bool),"local_T4_naive":cov=="T4_naive",
                       "local_CytoT_GZMHplus":cov=="CytoT_GZMH+","local_cM":author=="cM"}
                for mode,mask in masks.items():
                    n=int(mask.sum()); cells[mode][rep,a,i]=n; abundance[mode][rep,a,i]=n/take
                    if n:
                        b=bases[mode]
                        means[mode][rep,a,i]=project_mean(counts[mask].tocsr(),thinned_lib[mask],b["pos"],b["mean"],b["sd"],b["loadings"])
                for c,cell_type in enumerate(CELL_TYPES_S3):
                    genes[rep,a,i,c,mapped]=pseudobulk_logcpm(counts,thinned_lib,author==cell_type,gene_pos)
                zscore=(genes[rep,a,i,CELL_TYPES_S3.index("cM")].astype(float)-module_mean)/module_sd
                bio=meta.to_dict()
                bio.update(dataset_id=d,repeat=rep,global_cells=take,cells_cM=int((author=="cM").sum()),
                           fraction_T4_naive=float(masks["local_T4_naive"].mean()),
                           fraction_CytoT_GZMHplus=float(masks["local_CytoT_GZMHplus"].mean()),fraction_cM=float(masks["local_cM"].mean()),
                           module_Up_Pan=nanmean_safe(zscore[up_pan]),module_Up_Monocyte=nanmean_safe(zscore[up_mono]),
                           achieved_mean_UMI=float(thinned_lib.mean()),under_depth=available<u-1e-8)
                biology.append(bio)
                realization.append({"dataset_id":d,"repeat":rep,"donor_id":donor,"cells":take,"target_U":u,
                    "under_cell_capacity":take<int(design.S_cells_per_donor),"full_mean_UMI_selected_cells":available,
                    "thinning_probability":p,"achieved_mean_UMI":float(thinned_lib.mean()),"under_depth":available<u-1e-8,
                    "cells_T4_naive":int(masks["local_T4_naive"].sum()),"cells_CytoT_GZMHplus":int(masks["local_CytoT_GZMHplus"].sum()),
                    "cells_cM":int(masks["local_cM"].sum())})
        if (i+1)%10==0 or i+1==len(target):
            log(f"Threshold realizations: {i+1}/{len(target)} donors; {len(designs)} distinct designs x {REPEATS} cell repeats")
    del raw
    gc.collect()
    np.testing.assert_allclose(genes[0,di[PRIMARY]],old_primary_genes,atol=1e-6,rtol=1e-6,equal_nan=True)
    replay=[]
    for mode in MODES:
        for name,current in [("mean",means[mode][0,di[PRIMARY]]),("cells",cells[mode][0,di[PRIMARY]]),("abundance",abundance[mode][0,di[PRIMARY]])]:
            previous=old_factors[f"{PRIMARY}__{mode}__{name}"]
            np.testing.assert_allclose(current,previous,atol=1e-6,rtol=1e-6,equal_nan=True)
            replay.append({"check":mode+"_"+name,"max_abs_difference":float(np.nanmax(np.abs(current-previous)))})
    replay.append({"check":"primary_gene_pseudobulk","max_abs_difference":float(np.nanmax(np.abs(genes[0,di[PRIMARY]]-old_primary_genes)))})
    np.savez_compressed(out/"GENE_CHECKPOINT.npz",values=genes,datasets=np.asarray(datasets),donor_ids=target.donor_id.to_numpy(str),
                        genes=table.gene.to_numpy(str),mapped=mapped,cell_types=np.asarray(CELL_TYPES_S3))
    payload={"datasets":np.asarray(datasets),"donor_ids":target.donor_id.to_numpy(str)}
    for mode in MODES:
        payload[mode+"__mean"]=means[mode]; payload[mode+"__cells"]=cells[mode]; payload[mode+"__abundance"]=abundance[mode]
    np.savez_compressed(out/"FACTOR_CHECKPOINT.npz",**payload)
    pd.DataFrame(realization).to_csv(out/"DATASET_REALIZATION_BY_DONOR.csv",index=False)
    pd.DataFrame(biology).to_csv(out/"DONOR_BIOLOGY_SUMMARIES.csv",index=False)
    pd.DataFrame(replay).to_csv(out/"MATERIALIZATION_REPLAY_AUDIT.csv",index=False)
    json_out(out/"MATERIALIZATION_STATUS.json",{"status":"PASS_FROZEN_OPTIMAL_REPLAY","datasets":datasets,"repeats":REPEATS})
    log("Materialization saved; historical Optimal pseudobulk and all factor summaries reproduced.")


def fixed_biology_inputs(frame, full_frame):
    """Only the new study fixes donor precision weights; correlation unchanged."""
    result=primary_biology_values("current",{"current":frame})
    for ep,(x,weight,kind) in list(result.items()):
        if kind=="wls":
            result[ep]=(x,full_frame["cells_cM" if ep in ("BIO4_CM_UP_PAN","BIO5_CM_UP_MONOCYTE") else "global_cells"].to_numpy(float),kind)
    return result


def interval(x, minimum=950):
    x=np.asarray(x,float); v=x[np.isfinite(x)]
    return (int(len(v)), *np.quantile(v,[.025,.975])) if len(v)>=minimum else (int(len(v)),np.nan,np.nan)


def direction_ok(value, ep):
    return bool(np.isfinite(value) and (value>0 if EXPECTED[ep]=="positive" else value<0))


def analyze(out):
    protocol=checked_protocol(out); verify_execution(out)
    if (out/"ANALYSIS_STATUS.json").exists():
        raise FileExistsError("Completed analysis is immutable")
    target=pd.read_csv(out/"TARGET_DONORS.csv",dtype={"donor_id":str}).sort_values("donor_id").reset_index(drop=True)
    designs=pd.read_csv(out/"THRESHOLD_DESIGNS.csv")
    entries=pd.read_csv(out/"EVALUATION_UNIVERSE_LOCK.csv"); panel=entries.in_primary_panel.to_numpy(bool)
    with np.load(out/"GENE_CHECKPOINT.npz",allow_pickle=False) as z:
        genes=z["values"]; datasets=z["datasets"].astype(str).tolist(); mapped=z["mapped"]
        gene_lookup={g:j for j,g in enumerate(z["genes"].astype(str))}
        np.testing.assert_array_equal(z["donor_ids"].astype(str),target.donor_id)
    f=np.load(out/"FACTOR_CHECKPOINT.npz",allow_pickle=False)
    np.testing.assert_array_equal(f["datasets"].astype(str),datasets)
    dfull=datasets.index(FULL); dprimary=datasets.index(PRIMARY); nd=len(datasets)
    all_bio=pd.read_csv(out/"DONOR_BIOLOGY_SUMMARIES.csv",dtype={"donor_id":str})
    bio={(r,d):all_bio[all_bio.repeat.eq(r)&all_bio.dataset_id.eq(d)].sort_values("donor_id").reset_index(drop=True)
         for r in range(REPEATS) for d in datasets}
    for b in bio.values():
        np.testing.assert_array_equal(b.donor_id,target.donor_id)
    full_weights=bio[0,FULL].global_cells.to_numpy(float)
    manifest=pd.read_csv(MANIFEST,dtype={"donor_id":str})
    models,age_mean,age_sd,keep,_=reconstruct_pilot_models(manifest,BASE/"step5_disease_mi")
    nuisance=nuisance_raw(target,age_mean,age_sd)[0][:,keep]
    y=target.disease.astype(str).eq(SLE).to_numpy(int)
    coords={}; scores={}; mi=np.empty((REPEATS,nd,len(MODES)))
    auc=np.empty((REPEATS,nd,len(MODES))); i_infty={}
    for m,mode in enumerate(MODES):
        with np.load(protocol["source_paths"]["contract_"+mode],allow_pickle=True) as z:
            i_infty[mode]=float(z["I_infinity"][0])
        coords[mode]=[]; scores[mode]=np.empty((REPEATS,nd,len(target)))
        for r in range(REPEATS):
            current=[]
            for a,d in enumerate(datasets):
                h=disease_coordinates(mode,f[mode+"__mean"][r,a],f[mode+"__cells"][r,a],f[mode+"__abundance"][r,a],models[mode])
                score=fixed_disease_score(mode,f[mode+"__mean"][r,a],f[mode+"__cells"][r,a],f[mode+"__abundance"][r,a],nuisance,models[mode])
                current.append(h); scores[mode][r,a]=score
                mi[r,a,m]=information_from_rho(multivariate_plugin_rho(h,target,models[mode]))
                auc[r,a,m]=roc_auc_score(y,score)
            coords[mode].append(np.asarray(current))
        coords[mode]=np.asarray(coords[mode])
    old=pd.read_csv(protocol["source_paths"]["old_RI"])
    replay=[]
    for a,d in [(dprimary,PRIMARY),(dfull,FULL)]:
        for m,mode in enumerate(MODES):
            old_i=float(old.loc[old.dataset_id.eq(d)&old["mode"].eq(mode),"I_observed"].iloc[0])
            np.testing.assert_allclose(mi[0,a,m],old_i,atol=1e-7,rtol=1e-6)
            replay.append({"check":d+"_"+mode+"_I","absolute_difference":abs(mi[0,a,m]-old_i)})
    ev=evaluator()
    realization=pd.read_csv(out/"DATASET_REALIZATION_BY_DONOR.csv")
    predicted={}; representative=[]
    for r in range(REPEATS):
        for a,d in enumerate(datasets):
            if d==FULL:
                sf=bio[r,d].global_cells.to_numpy(); uf=bio[r,d].achieved_mean_UMI.to_numpy()
            else:
                sub=realization[realization.repeat.eq(r)&realization.dataset_id.eq(d)]
                sf=sub.cells.to_numpy(); uf=sub.achieved_mean_UMI.to_numpy()
            srep=float(np.median(sf)); uraw=float(np.median(uf)); urep=float(np.clip(uraw,U_MIN,U_MAX))
            predicted[r,d]=ev.ri_vector(srep,urep)
            representative.append({"dataset_id":d,"repeat":r,"S_median":srep,"U_median_raw":uraw,
                                   "U_for_model":urep,"U_clipped_to_trusted_range":abs(uraw-urep)>1e-8,
                                   "note":"median-resource approximation; not exact donor-specific prediction"})
    pd.DataFrame(representative).to_csv(out/"RMT_REPRESENTATIVE_DESIGNS.csv",index=False)
    effect_rows=[]; metric_rows=[]; sentinel_rows=[]; information_rows=[]; boot_summary=[]
    effects=np.empty((REPEATS,nd,len(entries))); pvals=np.empty_like(effects)
    sentinel=np.empty((REPEATS,nd,len(ENDPOINTS)))
    fixed_inputs={}
    for r in range(REPEATS):
        for a,d in enumerate(datasets):
            effects[r,a],pvals[r,a]=effect_vectors(genes[r,a],full_weights,target,entries,mapped,gene_lookup)
            fixed_inputs[r,d]=fixed_biology_inputs(bio[r,d],bio[r,FULL])
            original_inputs=primary_biology_values(d,{d:bio[r,d]})
            for e,ep in enumerate(ENDPOINTS):
                fits,value=endpoint_estimate(ep,fixed_inputs[r,d][ep],target); sentinel[r,a,e]=value
                _,legacy=endpoint_estimate(ep,original_inputs[ep],target)
                for fit in fits:
                    sentinel_rows.append({"dataset_id":d,"repeat":r,"endpoint_id":ep,"weighting":"fixed_Full_donor_weights",**fit})
                sentinel_rows.append({"dataset_id":d,"repeat":r,"endpoint_id":ep,"weighting":"legacy_arm_specific_weights",
                                      "stratum":"meta_legacy","estimate":legacy})
    for r in range(REPEATS):
        for a,d in enumerate(datasets):
            metrics=panel_metrics(effects[r,a],pvals[r,a],effects[r,dfull],pvals[r,dfull],panel)
            valid=panel&np.isfinite(effects[r,a])&np.isfinite(effects[r,dfull])
            metrics["NRMSE_available_panel_secondary"]=strict_nrmse(effects[r,a],effects[r,dfull],valid)
            legacy,lp=effect_vectors(genes[r,a],bio[r,d].global_cells.to_numpy(float),target,entries,mapped,gene_lookup)
            lfull,lfp=effect_vectors(genes[r,dfull],bio[r,FULL].global_cells.to_numpy(float),target,entries,mapped,gene_lookup)
            metrics["NRMSE_legacy_arm_specific_weights"]=strict_nrmse(legacy,lfull,panel)
            metric_rows.append({"dataset_id":d,"repeat":r,**metrics,
                                "sentinel_directions_retained":sum(direction_ok(sentinel[r,a,e],ep) for e,ep in enumerate(ENDPOINTS))})
            er=entries.copy(); er["dataset_id"]=d; er["repeat"]=r; er["estimate_fixed_Full_weights"]=effects[r,a]
            er["p_fixed_Full_weights"]=pvals[r,a]; er["reference_effect_fixed_Full_weights"]=effects[r,dfull]
            er["estimate_legacy_weights"]=legacy; effect_rows.append(er)
            for m,mode in enumerate(MODES):
                denom=mi[r,dfull,m]
                information_rows.append({"dataset_id":d,"repeat":r,"mode":mode,
                    "I_observed_plugin":mi[r,a,m],"I_Full_observed_plugin":denom,"I_infinity_frozen":i_infty[mode],
                    "observed_RI_infinity_normalized_proxy":mi[r,a,m]/i_infty[mode],
                    "observed_retention_vs_Full":mi[r,a,m]/denom if denom>=.02 else np.nan,
                    "model_RI_representative_infinity_normalized":predicted[r,d][mode],
                    "model_retention_representative_vs_Full":predicted[r,d][mode]/predicted[r,FULL][mode],
                    "fixed_pilot_score_AUC":auc[r,a,m],"fixed_pilot_score_AUC_Full":auc[r,dfull,m],
                    "fixed_pilot_score_AUC_difference_from_Full":auc[r,a,m]-auc[r,dfull,m],
                    "fixed_pilot_score_Pearson_to_Full":float(np.corrcoef(scores[mode][r,a],scores[mode][r,dfull])[0,1]),
                    "local_donors_below_5_cells":int((f[mode+"__cells"][r,a]<5).sum()) if mode!="global" else 0})
    pd.DataFrame(replay).to_csv(out/"INFORMATION_REPLAY_AUDIT.csv",index=False)
    pd.DataFrame(metric_rows).to_csv(out/"DISEASE_EFFECT_METRICS.csv",index=False)
    pd.concat(effect_rows,ignore_index=True).to_csv(out/"GENE_EFFECTS_ALL_REPEATS.csv",index=False)
    pd.DataFrame(sentinel_rows).to_csv(out/"BIOLOGICAL_SENTINEL_EFFECTS.csv",index=False)
    pd.DataFrame(information_rows).to_csv(out/"INFORMATION_AND_FIXED_SCORE_METRICS.csv",index=False)
    score_payload={"datasets":np.asarray(datasets),"donor_ids":target.donor_id.to_numpy(str)}
    score_payload.update({m:scores[m] for m in MODES})
    np.savez_compressed(out/"DONOR_FIXED_SCORES.npz",**score_payload)
    indices=np.asarray(list(stratified_indices(target,BOOTSTRAPS,BOOTSTRAP_SEED)))
    info_intervals=[]; sentinel_intervals=[]; gene_intervals=[]
    for r in range(REPEATS):
        log(f"Paired donor bootstrap for cell/thinning repeat {r+1}/{REPEATS}")
        bmi=np.full((BOOTSTRAPS,nd,len(MODES)),np.nan)
        bauc=np.full_like(bmi,np.nan)
        bsent=np.full((BOOTSTRAPS,nd,len(ENDPOINTS)),np.nan)
        bnrmse=np.full((BOOTSTRAPS,nd),np.nan)
        for b,index in enumerate(indices):
            frame=target.iloc[index].reset_index(drop=True)
            yb=y[index]
            full_effect=effect_vectors(genes[r,dfull,index],full_weights[index],frame,entries,mapped,gene_lookup,with_p=False)[0]
            for a,d in enumerate(datasets):
                fit=full_effect if a==dfull else effect_vectors(genes[r,a,index],full_weights[index],frame,entries,mapped,gene_lookup,with_p=False)[0]
                bnrmse[b,a]=strict_nrmse(fit,full_effect,panel)
                for m,mode in enumerate(MODES):
                    try:
                        bmi[b,a,m]=information_from_rho(multivariate_plugin_rho(coords[mode][r,a,index],frame,models[mode]))
                        bauc[b,a,m]=roc_auc_score(yb,scores[mode][r,a,index])
                    except (ValueError,np.linalg.LinAlgError):
                        pass
                for e,ep in enumerate(ENDPOINTS):
                    x,w,kind=fixed_inputs[r,d][ep]
                    try:
                        _,bsent[b,a,e]=endpoint_estimate(ep,(x[index],w[index],kind),frame)
                    except (ValueError,RuntimeError,np.linalg.LinAlgError):
                        pass
            if (b+1)%100==0:
                log(f"Cell repeat {r+1}: donor bootstrap {b+1}/{BOOTSTRAPS}")
        np.savez_compressed(out/f"PAIRED_DONOR_BOOTSTRAP_REPEAT_{r}.npz",indices=indices,
                            datasets=np.asarray(datasets),modes=np.asarray(MODES),endpoints=np.asarray(ENDPOINTS),
                            I=bmi,AUC=bauc,sentinel_effects=bsent,NRMSE=bnrmse)
        for a,d in enumerate(datasets):
            n,lo,hi=interval(bnrmse[:,a])
            ndiff,dlo,dhi=interval(bnrmse[:,a]-bnrmse[:,dprimary])
            gene_intervals.append({"dataset_id":d,"repeat":r,"valid_bootstraps":n,"NRMSE_CI95_low":lo,"NRMSE_CI95_high":hi,
                                   "paired_difference_from_original_valid":ndiff,"difference_from_original_CI95_low":dlo,"difference_from_original_CI95_high":dhi})
            for m,mode in enumerate(MODES):
                den=bmi[:,dfull,m]; ret=np.divide(bmi[:,a,m],den,out=np.full(BOOTSTRAPS,np.nan),where=den>=.02)
                n,lo,hi=interval(ret); na,alo,ahi=interval(bauc[:,a,m]-bauc[:,dfull,m])
                nr,rlo,rhi=interval(bmi[:,a,m]/i_infty[mode])
                npair,plo,phi=interval(np.divide(bmi[:,a,m]-bmi[:,dprimary,m],den,out=np.full(BOOTSTRAPS,np.nan),where=den>=.02))
                info_intervals.append({"dataset_id":d,"repeat":r,"mode":mode,"retention_valid_bootstraps":n,
                    "retention_vs_Full_CI95_low":lo,"retention_vs_Full_CI95_high":hi,
                    "infinity_RI_proxy_valid_bootstraps":nr,"infinity_RI_proxy_CI95_low":rlo,"infinity_RI_proxy_CI95_high":rhi,
                    "AUC_difference_valid_bootstraps":na,"AUC_difference_from_Full_CI95_low":alo,"AUC_difference_from_Full_CI95_high":ahi,
                    "retention_difference_from_original_valid":npair,"retention_difference_from_original_CI95_low":plo,"retention_difference_from_original_CI95_high":phi})
            for e,ep in enumerate(ENDPOINTS):
                n,lo,hi=interval(bsent[:,a,e]-bsent[:,dfull,e]); ne,elo,ehi=interval(bsent[:,a,e])
                sentinel_intervals.append({"dataset_id":d,"repeat":r,"endpoint_id":ep,"estimate":sentinel[r,a,e],
                    "Full_estimate":sentinel[r,dfull,e],"difference_from_Full":sentinel[r,a,e]-sentinel[r,dfull,e],
                    "expected_direction":EXPECTED[ep],"expected_direction_retained":direction_ok(sentinel[r,a,e],ep),
                    "valid_paired_bootstraps":n,"difference_from_Full_CI95_low":lo,"difference_from_Full_CI95_high":hi,
                    "estimate_valid_bootstraps":ne,"estimate_CI95_low":elo,"estimate_CI95_high":ehi})
    pd.DataFrame(info_intervals).to_csv(out/"INFORMATION_PAIRED_INTERVALS.csv",index=False)
    pd.DataFrame(sentinel_intervals).to_csv(out/"BIOLOGICAL_RETENTION_PAIRED_INTERVALS.csv",index=False)
    pd.DataFrame(gene_intervals).to_csv(out/"DISEASE_EFFECT_PAIRED_INTERVALS.csv",index=False)
    json_out(out/"ANALYSIS_STATUS.json",{"status":"COMPLETE_EXPLORATORY_RETENTION_ANALYSIS","cell_repeats":REPEATS,
                                         "paired_donor_bootstraps_per_repeat":BOOTSTRAPS,"historical_information_replay":True,
                                         "no_formal_noninferiority_or_all_information_retained_claim":True})
    log("All retention and paired uncertainty outputs saved.")


def report(out):
    protocol=checked_protocol(out); verify_execution(out)
    assert (out/"ANALYSIS_STATUS.json").exists()
    if (out/"RESULTS_SUMMARY.json").exists():
        raise FileExistsError("Completed report is immutable")
    designs=pd.read_csv(out/"THRESHOLD_DESIGNS.csv")
    info=pd.read_csv(out/"INFORMATION_AND_FIXED_SCORE_METRICS.csv")
    effect=pd.read_csv(out/"DISEASE_EFFECT_METRICS.csv")
    bio=pd.read_csv(out/"BIOLOGICAL_RETENTION_PAIRED_INTERVALS.csv")
    resources=pd.read_csv(out/"DATASET_REALIZATION_BY_DONOR.csv")
    rows=[]
    for r in designs.itertuples(index=False):
        i=info[info.dataset_id.eq(r.dataset_id)]; e=effect[effect.dataset_id.eq(r.dataset_id)]
        b=bio[bio.dataset_id.eq(r.dataset_id)]; z=resources[resources.dataset_id.eq(r.dataset_id)]
        d=r._asdict()
        d.pop("Index",None)
        global_values=i[i["mode"].eq("global")].observed_retention_vs_Full
        local_values=i[~i["mode"].eq("global")].groupby("repeat").observed_retention_vs_Full.min()
        d.update(observed_Global_retention_mean=global_values.mean(),observed_Global_retention_min=global_values.min(),
                 observed_Global_retention_max=global_values.max(),observed_worst_Local_retention_mean=local_values.mean(),
                 observed_worst_Local_retention_min=local_values.min(),observed_worst_Local_retention_max=local_values.max(),
                 NRMSE_fixed_Full_weights_mean=e.NRMSE_fixed_full_panel.mean(),NRMSE_fixed_Full_weights_min=e.NRMSE_fixed_full_panel.min(),
                 NRMSE_fixed_Full_weights_max=e.NRMSE_fixed_full_panel.max(),max_missing_panel_entries=e.missing_fixed_panel_entries.max(),
                 sentinel_directions_min=e.sentinel_directions_retained.min(),sentinel_directions_max=e.sentinel_directions_retained.max(),
                 global_AUC_mean=i[i["mode"].eq("global")].fixed_pilot_score_AUC.mean(),
                 under_depth_donors_max=int(z.groupby("repeat").under_depth.sum().max()),
                 under_cell_donors_max=int(z.groupby("repeat").under_cell_capacity.sum().max()))
        rows.append(d)
    summary=pd.DataFrame(rows); summary.to_csv(out/"THRESHOLD_RETENTION_SUMMARY.csv",index=False)
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    specs=[("budget_fraction_of_original","Nominal read-pair budget / original",100,".1f"),
           ("observed_Global_retention_mean","Global information proxy / Full",1,".3f"),
           ("observed_worst_Local_retention_mean","Worst local information proxy / Full",1,".3f"),
           ("NRMSE_fixed_Full_weights_mean","Disease-effect NRMSE (fixed weights)",1,".3f")]
    for ax,(col,title,scale,fmt) in zip(axes.flat,specs):
        pivot=summary.pivot(index="tau_G",columns="tau_L",values=col).sort_index()*scale
        mat=pivot.to_numpy(); im=ax.imshow(mat,cmap="viridis",aspect="auto")
        for y in range(3):
            for x in range(3):
                text="NA" if not np.isfinite(mat[y,x]) else format(mat[y,x],fmt)+( "%" if scale==100 else "")
                ax.text(x,y,text,ha="center",va="center",color="white",bbox=dict(facecolor="black",alpha=.25,edgecolor="none"))
        ax.set_xticks(range(3),[f"{v:.2f}" for v in pivot.columns]); ax.set_yticks(range(3),[f"{v:.2f}" for v in pivot.index])
        ax.set(xlabel="Each-local RI threshold",ylabel="Global RI threshold",title=title)
        fig.colorbar(im,ax=ax,shrink=.7)
    fig.suptitle("Threshold relaxation: descriptive means over 3 sampling repeats\nEmpirical information ratios are plug-in proxies, not true information guarantees",fontsize=12)
    fig.tight_layout(); fig.savefig(out/"THRESHOLD_RETENTION_HEATMAP.png",dpi=180); plt.close(fig)
    lines=["# SLE：放宽信息阈值后的资源代价与主要信息保留","",
           "原 Optimal、原图和历史四组结果未修改。九种预定阈值组合使用同一冻结模型；相同设计共享结果。",
           f"九组对应 {summary.dataset_id.nunique()} 个不同设计；每个设计三次细胞/UMI 抽样，每次 1,000 次疾病×祖源分层配对 donor bootstrap。",
           "","## 结果概览","",
           "表中信息保留是经验正则化协方差 MI 代理相对 Full 的比例，三次抽样均值；不是真实 MI 的无偏估计。",
           "","| Global阈值 | Local阈值 | cells/donor | UMI/cell | reads对/cell | 原预算比例 | Global代理/Full | 最低Local代理/Full | NRMSE | 方向保留范围 |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|" ]
    for r in summary.itertuples(index=False):
        lines.append(f"| {r.tau_G:.2f} | {r.tau_L:.2f} | {r.S_cells_per_donor} | {r.U_UMI_per_cell:.1f} | {r.R_read_pairs_per_cell:.1f} | {r.budget_fraction_of_original:.2%} | {r.observed_Global_retention_mean:.3f} | {r.observed_worst_Local_retention_mean:.3f} | {r.NRMSE_fixed_Full_weights_mean:.3f} | {r.sentinel_directions_min}–{r.sentinel_directions_max}/7 |")
    lines += ["","## 如何理解 retain","",
              "- 不预设新的 80%/90% 成功线；未指定生物学非劣效界限，不能凭差异不显著或方向一致宣称完整保留。",
              "- 信息、7 项 sentinel 效应大小/差值及其区间、固定疾病效应面板恢复需一起解读。",
              "- 经验信息比值可能 >1，来自有限样本/正则化代理估计；不证明降采样增加信息，bootstrap 不消除该偏差。",
              "- 模型阈值按 I/I_infinity 定义；经验 I/I_Full 与此不同。两种分母分别输出，未直接混用阈值。",
              "- 预测校准的 Full 与实际资源比较使用原流程的中位资源代表点，是异质 donor 的近似，不是精确逐 donor 预测。",
              "- 原 78 位 pilot 仍在 256 位队列中，为研究内回顾性分析，不是独立泛化验证。",
              "","## 公平性、边界和资源实现","",
              "- 新阈值比较固定 Full donor 权重；原 arm-specific 权重作为另列敏感性结果，历史结果不覆盖。",
              "- 1001 个 Full 定义效应条目保持固定；任何缺失使严格面板 NRMSE 无法计算，不删除困难项来改善成绩。",
              "- U=250 是模型可信深度下界；在边界处的最低成本不代表更浅测序没有价值。",
              "- 每位 donor 目标 S 一致，不足时仅使用可用细胞；深度不足时不补造。所有 donor 保留，缺口逐组逐重复单独报告。",
              "- 预算为模型换算的计划 raw GEX read pairs，不是实测 FASTQ 数或含捕获/建库的货币成本。",
              "- 保留作者细胞类型标签，没有验证浅测序后重新注释的稳定性。",
              "- 不同细胞重复的结果与各自 donor-bootstrap 区间分开报告，不将三次重复当成三倍独立 donor。区间为逐项描述性区间，不是多终点同时推断。",
              "","## QC 与复现","",
              "QC 技能用于复核并复用原始计数三项指标、注释验证的 13 个线粒体基因及全局/donor 分布图。原始 H5AD 全文件 SHA256 核验通过。",
              "原有 1,208,030 个细胞保留 100%，新增 QC 删除 0；设计降采样不是 QC 删除。未新增 doublet 检测或改变作者 QC。",
              "","关键文件：THRESHOLD_DESIGNS.csv、DONOR_RESOURCE_PREFLIGHT.csv、THRESHOLD_RETENTION_SUMMARY.csv、INFORMATION_PAIRED_INTERVALS.csv、BIOLOGICAL_RETENTION_PAIRED_INTERVALS.csv、DISEASE_EFFECT_PAIRED_INTERVALS.csv。"]
    (out/"README_阈值放宽与信息保留.md").write_text("\n".join(lines)+"\n")
    json_out(out/"RESULTS_SUMMARY.json",{"status":"COMPLETE","threshold_combinations":9,"distinct_designs":summary.dataset_id.nunique(),
             "sampling_repeats":REPEATS,"donor_bootstraps_per_repeat":BOOTSTRAPS,"original_Optimal_unchanged":True,
             "summary_rows":summary.to_dict("records")})
    files=sorted(p for p in out.rglob("*") if p.is_file() and p.name!="CHECKSUMS.sha256")
    (out/"CHECKSUMS.sha256").write_text("".join(f"{sha256(p)}  {p.relative_to(out)}\n" for p in files))
    log(summary[["tau_G","tau_L","S_cells_per_donor","U_UMI_per_cell","budget_fraction_of_original",
                 "observed_Global_retention_mean","observed_worst_Local_retention_mean","NRMSE_fixed_Full_weights_mean"]].to_string(index=False))


def main():
    p=argparse.ArgumentParser(); p.add_argument("--outdir",type=Path,default=DEFAULT_OUT)
    p.add_argument("--stage",choices=("materialize","analyze","report"),required=True)
    args=p.parse_args(); {"materialize":materialize,"analyze":analyze,"report":report}[args.stage](args.outdir)


if __name__=="__main__":
    main()
