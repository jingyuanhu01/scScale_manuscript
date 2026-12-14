#!/usr/bin/env python3
"""Numerically checked execution-only caching; frozen statistical protocol unchanged."""
import argparse
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

import sle_four_arm_core as core
import sle_step9_validation_analysis as legacy
import run_sle_threshold_retention as run
from run_sle_threshold_plan import DEFAULT_OUT, BASE, MANIFEST
from run_sle_step9_one_time_validation import independent_columns, SLE, sha256
from run_sle_four_arm_comparison import json_out
from sle_step9_validation_core import reconstruct_pilot_models, disease_coordinates

_active_frame=None
_meta=None
_fits={}


def metadata(frame):
    global _active_frame,_meta,_fits
    if _active_frame is not frame:
        _active_frame=frame; _fits={}
        _meta={"ancestry":frame.ancestry.astype(str).to_numpy(),
               "disease":frame.disease.astype(str).to_numpy(),
               "y":frame.disease.astype(str).eq(SLE).to_numpy(float),
               "male":frame.sex.astype(str).eq("male").to_numpy(float),
               "age":frame.age.to_numpy(float),
               "cohort":frame[[f"cohort_fraction_{i}" for i in (1,2,3)]].to_numpy(float)}
    return _meta


def cached_fit(frame, use, weights):
    m=metadata(frame)
    key=(use.tobytes(),weights[use].tobytes())
    if key not in _fits:
        n=int(use.sum())
        if n<12 or len(np.unique(m["disease"][use]))<2:
            _fits[key]=None
        else:
            age=m["age"][use]; age=(age-age.mean())/max(float(age.std()),1e-12)
            x=np.column_stack([np.ones(n),m["y"][use],m["male"][use],age,m["cohort"][use]])
            keep=independent_columns(x)
            if 1 not in keep:
                _fits[key]=None
            else:
                pos=int(np.flatnonzero(keep==1)[0]); root=np.sqrt(weights[use]/weights[use].mean())
                xw=x[:,keep]*root[:,None]; bread=np.linalg.pinv(xw.T@xw)
                hat=np.sum((xw@bread)*xw,axis=1); leverage=xw@bread[:,pos]
                _fits[key]=(root,xw,bread,pos,hat,leverage)
    return _fits[key]


def fit_many(values,weights,frame,ancestry,with_p=True):
    values=np.asarray(values,float); weights=np.asarray(weights,float)
    out=np.full(values.shape[1],np.nan); m=metadata(frame)
    finite=np.isfinite(values)
    if values.shape[1]==0:
        return out,out.copy(),out.copy(),0
    if not np.all(finite==finite[:,:1]):
        raise ValueError("gene-specific missingness")
    use=(m["ancestry"]==ancestry)&finite[:,0]&np.isfinite(weights)&(weights>0)
    fit=cached_fit(frame,use,weights)
    if fit is None:
        return out,out.copy(),out.copy(),int(use.sum())
    root,xw,bread,pos,hat,leverage=fit
    yw=values[use]*root[:,None]; beta=bread@(xw.T@yw); effect=beta[pos]
    if not with_p:
        return effect,out.copy(),out.copy(),int(use.sum())
    resid=yw-xw@beta; adjusted=resid/np.maximum(1.-hat,1e-6)[:,None]
    se=np.sqrt(np.maximum(np.sum((adjusted*leverage[:,None])**2,axis=0),0.))
    p=np.full_like(effect,np.nan); valid=se>0; p[valid]=2*norm.sf(np.abs(effect[valid]/se[valid]))
    return effect,p,se,int(use.sum())


def wls_many(values,weights,frame,ancestry,with_p=True):
    e,p,_,_=fit_many(values,weights,frame,ancestry,with_p)
    return e,p


def meta_wls(values,weights,frame):
    rows=[]; strata=[]
    for ancestry in ("Asian","European American"):
        e,p,se,n=fit_many(np.asarray(values)[:,None],weights,frame,ancestry,True)
        effect=float(e[0]); s=float(se[0])
        rows.append({"stratum":ancestry,"estimate":effect,"se":s,"p":float(p[0]),"n":n})
        if np.isfinite(s) and s>0:
            strata.append((effect,s))
    if strata:
        inv=np.asarray([1/(s*s) for _,s in strata]); es=np.asarray([e for e,_ in strata])
        estimate=float(np.sum(inv*es)/np.sum(inv)); se=float(math.sqrt(1/np.sum(inv)))
        p=float(2*norm.sf(abs(estimate/se)))
    else:
        estimate=se=p=np.nan
    rows.append({"stratum":"meta_IVW","estimate":estimate,"se":se,"p":p,"n":int(np.isfinite(values).sum())})
    return rows


def correlation(x,y,frame):
    m=metadata(frame); rows=[]; pieces=[]
    for ancestry in ("Asian","European American"):
        use=(m["y"]==1)&(m["ancestry"]==ancestry)&np.isfinite(x)&np.isfinite(y)
        n=int(use.sum())
        r=float(np.corrcoef(x[use],y[use])[0,1]) if n>=4 and np.std(x[use])>0 and np.std(y[use])>0 else np.nan
        rows.append({"stratum":ancestry,"estimate":r,"se":1/math.sqrt(n-3) if n>3 else np.nan,"p":np.nan,"n":n})
        if np.isfinite(r) and n>3:
            pieces.append((np.arctanh(np.clip(r,-.999999,.999999)),n-3))
    if pieces:
        z=float(sum(v*w for v,w in pieces)/sum(w for _,w in pieces)); rmeta=float(np.tanh(z))
        se=float(1/math.sqrt(sum(w for _,w in pieces)))
    else:
        rmeta=se=np.nan
    rows.append({"stratum":"meta_FisherZ","estimate":rmeta,"se":se,"p":np.nan,"n":int(sum(r["n"] for r in rows))})
    return rows


def plugin_rho(h,frame,model):
    m=metadata(frame)
    if "info" not in m:
        y=m["y"]; counts=np.bincount(y.astype(int),minlength=2)
        if np.any(counts==0):
            raise ValueError("both groups required")
        root=np.sqrt(len(y)/(2*counts[y.astype(int)]))
        mean=float(frame.age.mean()); sd=max(float(frame.age.std(ddof=0)),1e-12)
        c=np.column_stack([np.ones(len(y)),m["ancestry"]=="Asian",m["male"],(m["age"]-mean)/sd,m["cohort"]]).astype(float)
        cw=c*root[:,None]; hy=np.linalg.lstsq(cw,y*root,rcond=None)[0]
        sy=float(np.linalg.norm((y-c@hy)*root))
        if sy<=1e-12:
            raise ValueError("zero target residual variance")
        target=(y-c@hy)/sy*root
        m["info"]=(c,cw,root,target)
    c,cw,root,target=m["info"]
    hx=np.linalg.lstsq(cw,h*root[:,None],rcond=None)[0]
    residual=h-c@hx; sx=np.sqrt(np.sum((residual*root[:,None])**2,axis=0)); sx=np.where(sx>1e-12,sx,1.)
    x=residual/sx*root[:,None]; g=(x.T@target)*model["shrinkage"]
    value=float(g@np.linalg.solve(x.T@x+model["ridge"]*np.eye(x.shape[1]),g))
    return float(np.clip(value,0.,1.-1e-12))


def auc_rank(y,score):
    y=np.asarray(y); score=np.asarray(score)
    if not np.isfinite(score).all():
        raise ValueError("nonfinite score")
    npos=int((y==1).sum()); nneg=int((y==0).sum())
    if not npos or not nneg:
        raise ValueError("both classes required")
    ranks=rankdata(score,method="average")
    return float((ranks[y==1].sum()-npos*(npos+1)/2)/(npos*nneg))


def install():
    core.wls_many=wls_many
    legacy.meta_wls_effect=meta_wls; legacy.sle_correlation=correlation
    run.multivariate_plugin_rho=plugin_rho; run.roc_auc_score=auc_rank


def verify_equivalence(out):
    target=pd.read_csv(out/"TARGET_DONORS.csv",dtype={"donor_id":str}).sort_values("donor_id").reset_index(drop=True)
    entries=pd.read_csv(out/"EVALUATION_UNIVERSE_LOCK.csv")
    z=np.load(out/"GENE_CHECKPOINT.npz",allow_pickle=False)
    genes=z["values"]; mapped=z["mapped"]; names=z["datasets"].astype(str).tolist()
    lookup={g:j for j,g in enumerate(z["genes"].astype(str))}
    bio=pd.read_csv(out/"DONOR_BIOLOGY_SUMMARIES.csv",dtype={"donor_id":str})
    b={(r,d):bio[bio.repeat.eq(r)&bio.dataset_id.eq(d)].sort_values("donor_id").reset_index(drop=True) for r in range(3) for d in names}
    weights=b[0,run.FULL].global_cells.to_numpy(float)
    manifest=pd.read_csv(MANIFEST,dtype={"donor_id":str}); models,*_=reconstruct_pilot_models(manifest,BASE/"step5_disease_mi")
    f=np.load(out/"FACTOR_CHECKPOINT.npz",allow_pickle=False)
    original_wls=core.wls_many; original_meta=legacy.meta_wls_effect; original_corr=legacy.sle_correlation
    original_rho=run.multivariate_plugin_rho; original_auc=run.roc_auc_score
    errors={"gene_effect":0.,"gene_p":0.,"sentinel_estimate":0.,"sentinel_se":0.,"rho":0.,"auc":0.}
    cases=[(0,np.arange(len(target))),(2,np.arange(len(target)))]
    cases += [(0,i) for i in list(legacy.stratified_indices(target,3,20260824))]
    for rep,index in cases:
        frame=target.iloc[index].reset_index(drop=True)
        for a,d in enumerate(names):
            core.wls_many=original_wls
            old=core.effect_vectors(genes[rep,a,index],weights[index],frame,entries,mapped,lookup)
            core.wls_many=wls_many
            new=core.effect_vectors(genes[rep,a,index],weights[index],frame,entries,mapped,lookup)
            core.wls_many=original_wls
            for name,v,prev in zip(["gene_effect","gene_p"],new,old):
                np.testing.assert_allclose(v,prev,atol=1e-9,rtol=1e-7,equal_nan=True)
                errors[name]=max(errors[name],float(np.nanmax(np.abs(v-prev))))
            for ep,(x,w,kind) in run.fixed_biology_inputs(b[rep,d],b[rep,run.FULL]).items():
                prev=(original_meta if kind=="wls" else original_corr)(x[index],w[index],frame)
                new=(meta_wls if kind=="wls" else correlation)(x[index],w[index],frame)
                for key,name in [("estimate","sentinel_estimate"),("se","sentinel_se")]:
                    va=np.asarray([v[key] for v in new]); vb=np.asarray([v[key] for v in prev])
                    np.testing.assert_allclose(va,vb,atol=1e-9,rtol=1e-7,equal_nan=True)
                    errors[name]=max(errors[name],float(np.nanmax(np.abs(va-vb))))
            for mode in run.MODES:
                h=disease_coordinates(mode,f[mode+"__mean"][rep,a],f[mode+"__cells"][rep,a],f[mode+"__abundance"][rep,a],models[mode])[index]
                prev=original_rho(h,frame,models[mode]); val=plugin_rho(h,frame,models[mode])
                np.testing.assert_allclose(val,prev,atol=1e-10,rtol=1e-8)
                errors["rho"]=max(errors["rho"],abs(val-prev))
                score=h[:,0]; yy=frame.disease.eq(SLE).to_numpy(int)
                prev=original_auc(yy,score); val=auc_rank(yy,score)
                np.testing.assert_allclose(val,prev,atol=1e-12)
                errors["auc"]=max(errors["auc"],abs(val-prev))
    payload={"status":"PASS_NUMERICAL_EQUIVALENCE","verified_donor_frames":len(cases),"all_six_datasets_checked":True,
             "all_gene_effects_and_seven_sentinels_and_four_information_modes_checked":True,"maximum_absolute_errors":errors,
             "fast_source_sha256":sha256(Path(__file__)),"statistics_seeds_repeats_and_missingness_rules_unchanged":True}
    print(json.dumps(payload,indent=2),flush=True)
    json_out(out/"PERFORMANCE_EQUIVALENCE.json",payload)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--outdir",type=Path,default=DEFAULT_OUT)
    parser.add_argument("--verify-only",action="store_true"); args=parser.parse_args()
    if args.verify_only:
        verify_equivalence(args.outdir); return
    check=json.loads((args.outdir/"PERFORMANCE_EQUIVALENCE.json").read_text())
    assert check["status"]=="PASS_NUMERICAL_EQUIVALENCE" and check["fast_source_sha256"]==sha256(Path(__file__))
    if (args.outdir/"PERFORMANCE_EXECUTION_AMENDMENT.json").exists():
        raise FileExistsError("Fast execution already started")
    run.checked_protocol(args.outdir); run.verify_execution(args.outdir)
    for name in ("INFORMATION_AND_FIXED_SCORE_METRICS.csv","DISEASE_EFFECT_METRICS.csv","BIOLOGICAL_SENTINEL_EFFECTS.csv"):
        shutil.copy2(args.outdir/name,args.outdir/("SLOW_EXECUTION_POINT_REFERENCE_"+name))
    json_out(args.outdir/"PERFORMANCE_EXECUTION_AMENDMENT.json",{
        "date_utc":datetime.now(timezone.utc).isoformat(),"change":"cache repeated donor regression matrices and metadata; equivalent rank AUC",
        "original_script_unchanged":True,"original_protocol_unchanged":True,"all_statistical_parameters_and_random_seeds_unchanged":True,
        "reason":"reduce repeated DataFrame/regression construction during 3000 paired bootstrap draws",
        "fast_source_sha256":sha256(Path(__file__)),"numerical_equivalence_file":"PERFORMANCE_EQUIVALENCE.json",
        "unfinished_slow_bootstrap_discarded":True,"slow_point_estimates_preserved_for_replay":True})
    shutil.copy2(Path(__file__),args.outdir/"source_snapshot"/Path(__file__).name)
    install(); run.analyze(args.outdir)


if __name__=="__main__":
    main()
