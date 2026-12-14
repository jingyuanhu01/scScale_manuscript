#!/usr/bin/env python3
"""Cost-only SLE update; frozen information model and historical endpoints.

Independent new output307; original sources are never edited. Costs are
standardized literature-parameter accounting, NOT an actual procurement quote.
"""
from __future__ import annotations
import argparse
import json
import math
import shutil
import sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
import run_sle_threshold_plan as plan
import run_sle_threshold_retention as run
from run_sle_step6_dual_optimization import ContinuousRIEvaluator, LOCAL_MODES, MODE_FILES, SUPPORT_S, U_MIN,U_MAX
from run_sle_reads_aware_planning import umi_to_reads,reads_to_umi
from run_sle_four_arm_comparison import json_out
from run_sle_step9_one_time_validation import sha256

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'scinfodesign/outputs/307_sle_monetary_cost_update'
BASE=plan.BASE
OLD_GRID=ROOT/'scinfodesign/outputs/200_sle_threshold_retention'
DE_OLD=ROOT/'scinfodesign/outputs/203_sle_edger_detection_retention'
COMMIT='82039da57fb53839c7c88bdc6745aced4b7017b9'
A=5600/(6*20000)
B=14032/4.1e9

class FrozenEvaluator(ContinuousRIEvaluator):
    """Exactly replay existing deterministic support table, not a new fit."""
    def _build_support_models(self):
        frame=pd.read_csv(BASE/'planning/CONTINUOUS_LOCAL_SUPPORT_MODEL.csv')
        self.support_rows=frame.to_dict('records')
        x=np.log(SUPPORT_S.astype(float))
        for m in LOCAL_MODES:
            f=frame[frame['mode'].eq(m)].sort_values('S')
            np.testing.assert_array_equal(f.S,SUPPORT_S)
            n=np.maximum.accumulate(f.N_q10_raw.to_numpy(float))
            cover=np.clip(np.maximum.accumulate(f.coverage_q10_raw.to_numpy(float)),0,1)
            noise=f[['noise_q90_'+i for i in self.mode_spec[m]['factor_ids']]].to_numpy(float)
            noise=np.maximum(np.minimum.accumulate(np.where(np.isfinite(noise),noise,1e12),axis=0),1e-15)
            self.support_models[m]={'N':PchipInterpolator(x,n,extrapolate=False),
                'coverage':PchipInterpolator(x,cover,extrapolate=False),
                'log_noise':[PchipInterpolator(x,np.log(noise[:,j]),extrapolate=False) for j in range(noise.shape[1])]}

def evaluator():
    return FrozenEvaluator(plan.MANIFEST,BASE/'step3_reference',BASE/'step4_depth_law',BASE/'step5_disease_mi','all_eligible')

def cost(s,r,a=A,b=B):return 256*np.asarray(s)*(a+b*np.asarray(r))

def freeze(out):
    if out.exists():raise FileExistsError('Use a new directory; preserve existing runs.')
    paths=plan.source_paths()
    old=json.loads(paths['original_design'].read_text())
    audit=json.loads((ROOT/'scinfodesign/outputs/306_sle_cost_update_protocol/FROZEN_INFORMATION_MODEL_AUDIT.json').read_text())
    for entry in audit['source_files'].values():assert sha256(Path(entry['path']))==entry['sha256']
    out.mkdir(parents=True)
    for sub in ['source_snapshot','figures','logs']: (out/sub).mkdir()
    shutil.copytree(plan.PREVIOUS/'qc',out/'qc')
    for n in ['TARGET_DONORS.csv','EVALUATION_UNIVERSE_LOCK.csv']:
        shutil.copy2(paths['target' if n=='TARGET_DONORS.csv' else 'old_panel'],out/n)
    sensitivities=[dict(scenario='primary',a=A,b=B),dict(scenario='cell_half',a=A*.5,b=B),
        dict(scenario='cell_double',a=A*2,b=B),dict(scenario='read_units_x2',a=A,b=B*2),
        dict(scenario='retained_yield_085',a=A/.85,b=B)]
    lock=dict(version='SLE_COST_ONLY_LITERATURE_ACCOUNTING_V1',locked_at_utc=datetime.now(timezone.utc).isoformat(),
        primary_model='scPower budgetCalculation.libPrepCell(rounding=FALSE)',author_repository_commit=COMMIT,
        a_EUR_per_effective_cell=A,b_EUR_per_raw_GEX_read_pair=B,
        cost_formula='C=256*S*(a+b*R); incremental modeled prep+GEX sequencing only',
        reference_parameters=dict(kit_price_EUR=5600,reactions_per_kit=6,reference_cells_per_reaction=20000,
            flowcell_price_EUR=14032,reference_read_capacity=4.1e9),
        assumptions=dict(read_units='Primary treats one author read-depth unit as one raw GEX template/read pair; x2 conversion sensitivity prespecified.',
            cell_units='Standardized allocated price per effective cell, derived from full-utilization 20k measured-cell reference; not an empirically measured SLE post-QC yield or a new capture process.',
            retained_yield='Primary effective-cell price convention; 0.85 retained-yield accounting sensitivity prespecified. No cells/QC/doublet probabilities are altered.',
            procurement='Fractional allocated costs; no claim of reducing physical kit/flowcell purchases proportionally.',
            excluded_costs='No claim to include donor acquisition/labor/storage/overhead. Already incurred pilot cost is not counted twice. Fixed identical costs omitted from optimization.'),
        sensitivities=sensitivities,price_or_seed_selection_after_biological_results=False,
        optimization_targets=dict(global_RI=.75,each_local_RI=.60),
        biological_model_changed=False,new_mixing_or_batch_or_QC=False,
        sources=[f'https://raw.githubusercontent.com/heiniglab/scPower/{COMMIT}/R/power.R',
                 f'https://raw.githubusercontent.com/heiniglab/scPower/{COMMIT}/vignettes/reproduce-paper-plots.Rmd',
                 'https://www.nature.com/articles/s41467-021-26779-7'])
    json_out(out/'COST_MODEL_LOCK.json',lock)
    protocol=dict(version='SLE_MONETARY_COST_ONLY_RETROSPECTIVE_V1',locked_at_utc=lock['locked_at_utc'],
        classification='Exploratory retrospective within-study cost update; not independent validation or original preregistration',
        objective=lock['cost_formula'],global_thresholds=[.30,.50,.75],each_local_thresholds=[.20,.40,.60],
        original_thresholds=[.75,.60],original_design=old['selected_design'],central_bridge=old['central_bridge'],
        original_Optimal_unchanged=True,donors=256,pilot_donors_included=78,
        theory_model_refit_permitted=False,QC='Reuse author-QC 1208030 primary-state eligible cells; no new filters/doublets',
        cell_quota_rule='min(S, available); no donor deletion, no redistribution',
        sampling_repeats=3,cell_order_seeds=[20260822,20360822,20460822],thinning_seed_base=20260823,
        canonical_seed_rule='Historical IDs kept for identical old designs; otherwise deterministic T_S{S}_U{U:.6f}; no seed selection.',
        thinning='Original binomial UMI thinning including all-gene denominator, not FASTQ downsampling',
        primary_reporting='Fixed 502-association edgeR recovery; original seven sentinel effects; four information proxies; all repeats',
        statistical_weights='Original arm-specific sentinel WLS primary; fixed-Full-weight comparisons also report separately.',
        bootstrap=dict(repeats=1000,seed=20260824,unit='paired donor; stratified disease x ancestry'),
        fixed_Full_DE_reference=str(DE_OLD/'FULL_DISCOVERIES_LOCK.csv'),
        source_paths={k:str(v) for k,v in paths.items()},source_sha256={k:sha256(v) for k,v in paths.items()},
        h5ad_path=str(plan.DEFAULT_H5AD),h5ad_expected_sha256=json.loads((BASE/'evaluation/STEP9_EXECUTION_LOCK.json').read_text())['input_checksums']['h5ad'])
    json_out(out/'PROTOCOL_LOCK.json',protocol)
    json_out(out/'qc/CURRENT_QC_REVIEW.json',dict(status='REUSE_APPROVED_UNCHANGED_QC',
        original_before=1208030,new_removed=0,retained=1208030,retained_percent=100,
        metric_plots_visually_reviewed=True,mitochondrial_features=13,new_thresholds_applied=False,
        skill='lab-scrna-qc',reason='User explicitly requires frozen QC and biological pipeline.'))
    shutil.copy2(__file__,out/'source_snapshot'/Path(__file__).name)
    return protocol,lock

def planning(out):
    protocol,lock=freeze(out)
    ev=evaluator()
    old=protocol['original_design']; bridge=protocol['central_bridge']; uinf=bridge['u_infinity']; k=bridge['k_half_reads_per_cell']
    replay=ev.ri_vector(old['S_cells_per_donor'],old['U_UMI_per_cell'])
    for m,v in replay.items():np.testing.assert_allclose(v,old['RI_'+m],atol=2e-12,rtol=2e-12)
    json_out(out/'MODEL_REPLAY_AUDIT.json',dict(status='PASS',RI=replay,support_table_reused_without_fitting=True))
    grid=pd.read_csv(OLD_GRID/'INTEGER_S_OPTIMUM_AUDIT.csv')
    rows=[]; sensitivity_rows=[]; proof=[]; scans=[]
    reference_grid=pd.read_csv(OLD_GRID/'THRESHOLD_DESIGNS.csv')
    for g in [.30,.50,.75]:
        for l in [.20,.40,.60]:
            f=grid[np.isclose(grid.tau_G,g)&np.isclose(grid.tau_L,l)].copy()
            f['R']=umi_to_reads(f.U,uinf,k)
            f['cost_EUR']=cost(f.S,f.R)
            q=f.sort_values(['cost_EUR','reads_per_donor','S']).iloc[0]
            pred=ev.ri_vector(int(q.S),float(q.U))
            assert pred['global']>=g-2e-7 and all(pred[m]>=l-2e-7 for m in LOCAL_MODES)
            r=dict(threshold_id=f'G{g:.2f}_L{l:.2f}',tau_G=g,tau_L=l,role='threshold_grid',
                S_cells_per_donor=int(q.S),U_UMI_per_cell=float(q.U),R_read_pairs_per_cell=float(q.R),
                planned_read_pairs=256*float(q.reads_per_donor),cost_EUR=float(q.cost_EUR),
                prep_cost_EUR=256*q.S*A,sequencing_cost_EUR=256*q.reads_per_donor*B,
                **{'predicted_RI_'+m:v for m,v in pred.items()})
            rows.append(r)
            oldrow=reference_grid[np.isclose(reference_grid.tau_G,g)&np.isclose(reference_grid.tau_L,l)].iloc[0]
            assert int(f.S.min())<=int(q.S)<=int(oldrow.S_cells_per_donor)
            proof.append(dict(tau_G=g,tau_L=l,old_reads_min_S=int(oldrow.S_cells_per_donor),
                candidate_S_min=int(f.S.min()),candidate_S_max=int(f.S.max()),new_S=int(q.S),
                proof='Any S>old reads-minimum S has no smaller total reads at minimal feasible depth and strictly more cells; hence cannot improve linear cost with a>=0,b>0. Existing exhaustive scan covers all smaller feasible integers.'))
            scans.append(f)
    primary=next(r for r in rows if r['tau_G']==.75 and r['tau_L']==.60)
    primary['role']='primary_cost_optimum'
    for scenario in lock['sensitivities']:
        f=grid[np.isclose(grid.tau_G,.75)&np.isclose(grid.tau_L,.60)].copy(); f['R']=umi_to_reads(f.U,uinf,k)
        f['price']=cost(f.S,f.R,scenario['a'],scenario['b'])
        q=f.sort_values(['price','reads_per_donor','S']).iloc[0]
        r=dict(threshold_id=scenario['scenario'],tau_G=np.nan,tau_L=np.nan,role='price_sensitivity',
            S_cells_per_donor=int(q.S),U_UMI_per_cell=float(q.U),R_read_pairs_per_cell=float(q.R),
            planned_read_pairs=256*q.reads_per_donor,cost_EUR=float(cost(q.S,q.R)),
            scenario_cost_EUR=float(q.price),scenario_a=scenario['a'],scenario_b=scenario['b'],
            **{'predicted_RI_'+m:v for m,v in ev.ri_vector(int(q.S),float(q.U)).items()})
        sensitivity_rows.append(r)
        if scenario['scenario']!='primary':rows.append(r)
    rows.append(dict(threshold_id='old_reads_optimum',tau_G=np.nan,tau_L=np.nan,role='old_reference',
        S_cells_per_donor=old['S_cells_per_donor'],U_UMI_per_cell=old['U_UMI_per_cell'],
        R_read_pairs_per_cell=old['R_raw_GEX_read_pairs_per_cell'],planned_read_pairs=old['total_raw_GEX_read_pairs'],
        cost_EUR=float(cost(old['S_cells_per_donor'],old['R_raw_GEX_read_pairs_per_cell']))))
    budget=primary['cost_EUR']; rmin=float(umi_to_reads(U_MIN,uinf,k)); rmax=float(umi_to_reads(U_MAX,uinf,k))
    smin=max(1,math.ceil(budget/(256*(A+B*rmax))))
    smax=min(1000000,math.floor(budget/(256*(A+B*rmin))))
    if smin>smax:raise RuntimeError('No feasible equal-cost interval')
    for ident,s in [('depth_priority',smin),('balanced_log_midpoint',int(round(math.sqrt(smin*smax)))),('cells_priority',smax)]:
        r=budget/(256*s*B)-A/B
        assert rmin-1e-6<=r<=rmax+1e-6
        u=float(reads_to_umi(r,uinf,k))
        rows.append(dict(threshold_id=ident,tau_G=np.nan,tau_L=np.nan,role='equal_cost_baseline',
            S_cells_per_donor=s,U_UMI_per_cell=u,R_read_pairs_per_cell=r,planned_read_pairs=256*s*r,
            cost_EUR=float(cost(s,r)),prep_cost_EUR=256*s*A,sequencing_cost_EUR=256*s*r*B,
            **{'predicted_RI_'+m:v for m,v in ev.ri_vector(s,u).items()}))
    original_rows=reference_grid.drop_duplicates('dataset_id').to_dict('records')
    canonical=[]
    for row in rows:
        match=next((c for c in canonical if c['S']==row['S_cells_per_donor'] and abs(c['U']-row['U_UMI_per_cell'])<1e-5),None)
        if match is None:
            h=next((o for o in original_rows if int(o['S_cells_per_donor'])==row['S_cells_per_donor'] and abs(float(o['U_UMI_per_cell'])-row['U_UMI_per_cell'])<1e-5),None)
            dataset=str(h['dataset_id']) if h else f"T_S{row['S_cells_per_donor']}_U{row['U_UMI_per_cell']:.6f}"
            if h:row['U_UMI_per_cell']=float(h['U_UMI_per_cell'])
            match=dict(S=row['S_cells_per_donor'],U=row['U_UMI_per_cell'],dataset_id=dataset)
            canonical.append(match)
        row['dataset_id']=match['dataset_id']
        row['budget_fraction_of_original']=row['cost_EUR']/float(cost(old['S_cells_per_donor'],old['R_raw_GEX_read_pairs_per_cell']))
    frame=pd.DataFrame(rows)
    frame.to_csv(out/'THRESHOLD_DESIGNS.csv',index=False)
    pd.DataFrame(sensitivity_rows).to_csv(out/'PRICE_SENSITIVITY_PLANNING.csv',index=False)
    pd.DataFrame(proof).to_csv(out/'OPTIMALITY_CERTIFICATES.csv',index=False)
    pd.concat(scans).to_csv(out/'REPRICED_INTEGER_CANDIDATES.csv.gz',index=False,compression='gzip')
    opt=dict(primary,classification=protocol['classification'],cost_model=str(out/'COST_MODEL_LOCK.json'))
    assert opt['cost_EUR']<=float(cost(old['S_cells_per_donor'],old['R_raw_GEX_read_pairs_per_cell']))+1e-8
    json_out(out/'MONETARY_OPTIMUM.json',opt)
    summary=plan.preflight(out,frame,protocol)
    json_out(out/'PLANNING_STATUS.json',dict(status='PASS',distinct_designs=len(canonical),rows=len(frame),
        baseline_budget_EUR=budget,information_model_unchanged=True,
        raw_read_and_cell_unit_conventions_explicitly_assumed=True))
    names=['PROTOCOL_LOCK.json','COST_MODEL_LOCK.json','TARGET_DONORS.csv','EVALUATION_UNIVERSE_LOCK.csv','THRESHOLD_DESIGNS.csv','DONOR_RESOURCE_PREFLIGHT.csv']
    json_out(out/'PLANNING_LOCK_CHECKSUMS.json',{n:sha256(out/n) for n in names})
    print(frame[['threshold_id','dataset_id','S_cells_per_donor','U_UMI_per_cell','R_read_pairs_per_cell','cost_EUR']].to_string(index=False),flush=True)
    print(summary.to_string(index=False),flush=True)

def install():
    # Execution-only reuse of existing algorithms; no mutation of old source files.
    run.evaluator=evaluator

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['plan','materialize','analyze'],required=True)
    p.add_argument('--outdir',type=Path,default=OUT);args=p.parse_args()
    install()
    if args.stage=='plan':planning(args.outdir)
    elif args.stage=='materialize':run.materialize(args.outdir)
    else:
        import run_sle_threshold_retention_fast as fast
        fast.install();run.analyze(args.outdir)

if __name__=='__main__':main()
