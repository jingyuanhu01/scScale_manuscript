#!/usr/bin/env python3
"""Audit and summarize ALL monetary-update designs; never select by outcomes."""
from pathlib import Path
import argparse
import json
import shutil
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
import plot_sle_edger_retention as deplot
import run_sle_threshold_retention_fast as fast
from sle_step9_validation_analysis import primary_biology_values,FULL,PRIMARY
from run_sle_monetary_update import OUT,BASE,DE_OLD,A,B,cost,evaluator
from run_sle_four_arm_comparison import json_out
from run_sle_step9_one_time_validation import sha256

def point_sentinels():
    bio=pd.read_csv(OUT/'DONOR_BIOLOGY_SUMMARIES.csv',dtype={'donor_id':str})
    target=pd.read_csv(OUT/'TARGET_DONORS.csv',dtype={'donor_id':str}).sort_values('donor_id').reset_index(drop=True)
    rows=[]
    for (rep,d),f in bio.groupby(['repeat','dataset_id'],sort=False):
        f=f.sort_values('donor_id').reset_index(drop=True)
        np.testing.assert_array_equal(f.donor_id,target.donor_id)
        for ep,(x,w,kind) in primary_biology_values(d,{d:f}).items():
            fits=fast.meta_wls(x,w,target) if kind=='wls' else fast.correlation(x,w,target)
            for fit in fits:rows.append(dict(dataset_id=d,repeat=rep,endpoint_id=ep,weighting='legacy_arm_specific_weights',**fit))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'BIOLOGICAL_SENTINEL_EFFECTS_LEGACY_WEIGHTS.csv',index=False)
    old=pd.read_csv(BASE/'evaluation/BIOLOGICAL_SENTINEL_EFFECTS.csv')
    replay=result[result['repeat'].eq(0)&result.dataset_id.isin([FULL,PRIMARY])]
    both=replay.merge(old,on=['dataset_id','endpoint_id','stratum'],suffixes=('_new','_old'),validate='one_to_one')
    for col in ['estimate','se','p']:
        np.testing.assert_allclose(both[col+'_new'],both[col+'_old'],atol=1e-10,rtol=1e-7,equal_nan=True)
    json_out(OUT/'SENTINEL_REPLAY_AUDIT.json',dict(status='PASS',matched_rows=len(both),same_original_models_and_weights=True))
    selected=json.loads((OUT/'MONETARY_OPTIMUM.json').read_text())['dataset_id']
    dest=OUT/'figure_evaluation';dest.mkdir(exist_ok=True)
    plot_bio=bio[bio['repeat'].eq(0)&bio.dataset_id.isin([FULL,selected])].copy()
    plot_effect=result[result['repeat'].eq(0)&result.dataset_id.isin([FULL,selected])].copy()
    plot_bio['actual_dataset_id']=plot_bio.dataset_id
    plot_effect['actual_dataset_id']=plot_effect.dataset_id
    plot_bio['dataset_id']=plot_bio.dataset_id.replace({selected:PRIMARY})
    plot_effect['dataset_id']=plot_effect.dataset_id.replace({selected:PRIMARY})
    plot_bio.to_csv(dest/'DONOR_BIOLOGY_SUMMARIES.csv',index=False)
    plot_effect.to_csv(dest/'BIOLOGICAL_SENTINEL_EFFECTS.csv',index=False)
    json_out(dest/'DISPLAY_ID_MAP.json',{'display_id':PRIMARY,'actual_new_design_id':selected,
        'purpose':'Compatibility with original figure renderer only; scientific dataset identifiers preserved in source tables.',
        'repeat':0})

def summarize_de():
    out=OUT/'de'
    assert json.loads((out/'EDGER_DESIGNS_STATUS.json').read_text())['status']=='PASS'
    ref=pd.read_csv(out/'FULL_DISCOVERIES_LOCK.csv');assert len(ref)==502
    display=pd.read_csv(out/'DISPLAY_ROWS_LOCK.csv')
    runs=pd.read_csv(out/'RUN_MANIFEST.csv');designs=pd.read_csv(out/'THRESHOLD_DESIGNS.csv')
    frames=[];summaries=[];modules=[];strata=[];genome_rows=[];audits=[]
    full=deplot.read_run(out,'full')
    full_ref=deplot.compare(ref,full)
    assert full_ref.retained.all()
    for r in runs.itertuples(index=False):
        result=full if r.run_id=='full' else deplot.read_run(out,r.run_id)
        for (ct,anc),f in result.groupby(['cell_type','ancestry']):
            calc=false_discovery_control(f.PValue.to_numpy(float),method='bh')
            np.testing.assert_allclose(calc,f.FDR,atol=1e-12,rtol=1e-8)
            np.testing.assert_array_equal(f.is_DE,f.status.eq('estimable')&f.FDR.lt(.05)&f.logFC.abs().gt(.5))
            audits.append(dict(run_id=r.run_id,cell_type=ct,ancestry=anc,n_tested=len(f),status='PASS'))
        frame=deplot.compare(ref,result);frame['dataset_id']=r.dataset_id;frame['repeat']=r.repeat
        frames.append(frame)
        summaries.append(dict(dataset_id=r.dataset_id,repeat=r.repeat,**deplot.metrics(frame)))
        for m,g in frame.groupby('module'):modules.append(dict(dataset_id=r.dataset_id,repeat=r.repeat,module=m,**deplot.metrics(g)))
        for grouping in ['cell_type','ancestry']:
            for value,f in frame.groupby(grouping):
                strata.append(dict(dataset_id=r.dataset_id,repeat=r.repeat,grouping=grouping,
                    stratum=value,**deplot.metrics(f)))
        whole=full[['raw_index','cell_type','ancestry','logFC','is_DE']].rename(columns={'logFC':'full_logFC','is_DE':'full_is_DE'}).merge(result,on=['raw_index','cell_type','ancestry'],validate='one_to_one')
        hit=whole.full_is_DE&whole.is_DE&(np.sign(whole.full_logFC)==np.sign(whole.logFC))
        genome_rows.append(dict(dataset_id=r.dataset_id,repeat=r.repeat,n_Full_DE=int(whole.full_is_DE.sum()),
            n_design_DE=int(whole.is_DE.sum()),n_same_sign_overlap=int(hit.sum()),
            recovery_fraction=float(hit.sum()/whole.full_is_DE.sum()),
            overlap_precision_not_truth=float(hit.sum()/whole.is_DE.sum()) if whole.is_DE.any() else np.nan))
        print('Audited DE:',r.run_id,flush=True)
    allrows=pd.concat(frames,ignore_index=True)
    allrows.to_csv(out/'DETECTION_RETENTION_ALL_REPEATS.csv',index=False)
    metrics=pd.DataFrame(summaries);metrics.to_csv(out/'DETECTION_RETENTION_METRICS.csv',index=False)
    pd.DataFrame(modules).to_csv(out/'MODULE_RETENTION_METRICS.csv',index=False)
    strata=pd.DataFrame(strata)
    totals=strata.groupby(['dataset_id','repeat','grouping']).agg(
        n=('n_full_discoveries','sum'),hits=('n_retained','sum')).reset_index()
    assert totals.n.eq(502).all()
    check=totals.merge(metrics[['dataset_id','repeat','n_retained']],on=['dataset_id','repeat'],validate='many_to_one')
    np.testing.assert_array_equal(check.hits,check.n_retained)
    strata.to_csv(out/'CELLTYPE_AND_ANCESTRY_RETENTION_METRICS.csv',index=False)
    pd.DataFrame(genome_rows).to_csv(out/'ALL_GENOME_RETENTION_METRICS.csv',index=False)
    pd.DataFrame(audits).to_csv(out/'BH_AND_DE_RULE_AUDIT.csv',index=False)
    averaged=metrics.groupby('dataset_id',sort=False).agg(
        recovery_mean=('retention_fraction','mean'),recovery_SD=('retention_fraction','std'),
        recovery_min=('retention_fraction','min'),recovery_max=('retention_fraction','max'),
        n_Full=('n_full_discoveries','first'),n_recovered_mean=('n_retained','mean'),
        n_not_estimable_max=('n_not_estimable','max'),logFC_NRMSE_mean=('logFC_NRMSE_available','mean')).reset_index()
    table=designs.merge(averaged,on='dataset_id',validate='many_to_one')
    # Enrich the final reporting copy, never edit the pre-outcome design lock.
    ev=evaluator()
    for i,row in table.iterrows():
        if row.role=='old_reference':
            for mode,value in ev.ri_vector(row.S_cells_per_donor,row.U_UMI_per_cell).items():
                table.loc[i,'predicted_RI_'+mode]=value
    table['cost_at_primary_prices_EUR']=table.cost_EUR
    table['cost_at_own_scenario_prices_EUR']=table.scenario_cost_EUR.fillna(table.cost_EUR)
    sensitivity=table[table.role.isin(['primary_cost_optimum','price_sensitivity'])].copy()
    historical=table[table.role.eq('old_reference')].iloc[0]
    sensitivity['old_design_at_own_scenario_prices_EUR']=[float(cost(historical.S_cells_per_donor,
        historical.R_read_pairs_per_cell,r.scenario_a if np.isfinite(r.scenario_a) else A,
        r.scenario_b if np.isfinite(r.scenario_b) else B)) for r in sensitivity.itertuples()]
    sensitivity['cost_reduction_vs_old_same_prices']=1-sensitivity.cost_at_own_scenario_prices_EUR/sensitivity.old_design_at_own_scenario_prices_EUR
    sensitivity.to_csv(OUT/'PRICE_SENSITIVITY_RESULTS.csv',index=False)
    table.to_csv(OUT/'ALL_DESIGN_RESULTS.csv',index=False)
    grid=table[table.tau_G.notna()].copy()
    grid.to_csv(OUT/'THRESHOLD_GRID_RESULTS.csv',index=False)
    grid.rename(columns={'recovery_mean':'retention_mean','recovery_min':'retention_min','recovery_max':'retention_max',
        'n_recovered_mean':'n_retained_mean','logFC_NRMSE_mean':'logFC_NRMSE_available_mean'}).to_csv(out/'THRESHOLD_RETENTION_SUMMARY.csv',index=False)
    fig_source=allrows[allrows.reference_id.isin(display.reference_id)].merge(display[['reference_id','display_row']],on='reference_id',validate='many_to_one')
    fig_source.to_csv(out/'FIGURE_DISPLAY_SOURCE_ALL_REPEATS.csv',index=False)
    low_id=designs[np.isclose(designs.tau_G,.3)&np.isclose(designs.tau_L,.2)].dataset_id.iloc[0]
    high_id=designs[designs.role.eq('primary_cost_optimum')].dataset_id.iloc[0]
    low_n=allrows[allrows.dataset_id.eq(low_id)].groupby('reference_id').retained.sum().rename('low_repeats_recovered')
    high_n=allrows[allrows.dataset_id.eq(high_id)].groupby('reference_id').retained.sum().rename('primary_repeats_recovered')
    transitions=ref[['reference_id','gene','cell_type','ancestry','module','logFC']].merge(low_n,on='reference_id',validate='one_to_one').merge(high_n,on='reference_id',validate='one_to_one')
    transitions['in_unchanged_main_display']=transitions.reference_id.isin(display.loc[~display.module.eq('Unassigned'),'reference_id'])
    transitions['low0of3_primary3of3']=transitions.low_repeats_recovered.eq(0)&transitions.primary_repeats_recovered.eq(3)
    transitions.to_csv(OUT/'ALL_502_LOW_VS_PRIMARY_RECOVERY_TRANSITIONS.csv',index=False)
    # Exact old resource/seed realization must reproduce the historical edgeR results.
    old=pd.read_csv(DE_OLD/'DETECTION_RETENTION_ALL_REPEATS.csv')
    legacy=allrows[allrows.dataset_id.isin([FULL,PRIMARY])]
    cmp=legacy.merge(old,on=['reference_id','dataset_id','repeat'],suffixes=('_new','_old'),validate='one_to_one')
    for col in ['logFC','FDR','PValue']:
        np.testing.assert_allclose(cmp[col+'_new'],cmp[col+'_old'],atol=1e-8,rtol=2e-6,equal_nan=True)
    np.testing.assert_array_equal(cmp.retained_new,cmp.retained_old)
    json_out(out/'INDEPENDENT_AUDIT.json',dict(status='PASS',n_reference=502,reference_unchanged=True,
        BH_and_DE_rules_recomputed=True,n_test_families=len(audits),all_repeats_reported=True,
        old_Full_and_Optimal_replay_rows=len(cmp),no_outcome_based_selection=True))
    print(table[['threshold_id','dataset_id','cost_EUR','recovery_mean','recovery_SD']].to_string(index=False),flush=True)

def finalize_tables():
    designs=pd.read_csv(OUT/'THRESHOLD_DESIGNS.csv')
    realization=pd.read_csv(OUT/'DATASET_REALIZATION_BY_DONOR.csv')
    physical=realization.groupby(['dataset_id','repeat']).agg(actual_cells=('cells','sum'),
        under_cell_capacity_donors=('under_cell_capacity','sum'),under_depth_donors=('under_depth','sum'),
        median_donor_mean_UMI=('achieved_mean_UMI','median')).reset_index()
    pooled=pd.read_csv(OUT/'POOLED_CELL_UMI_METRICS.csv')
    physical=physical.merge(pooled,on=['dataset_id','repeat'],validate='one_to_one')
    np.testing.assert_array_equal(physical.actual_cells,physical.cells)
    physical.to_csv(OUT/'REALIZED_RESOURCES_ALL_REPEATS.csv',index=False)
    # Keep per-cell pooled medians distinct from medians of donor means.
    table=designs.merge(physical.groupby('dataset_id').agg(actual_cells=('actual_cells','first'),
        under_cells=('under_cell_capacity_donors','max'),under_depth=('under_depth_donors','max'),
        median_of_donor_means=('median_donor_mean_UMI','mean')).reset_index(),on='dataset_id',validate='many_to_one')
    umi=physical.groupby('dataset_id').agg(pooled_cell_median_UMI_mean=('pooled_cell_median_UMI','mean'),
        pooled_cell_median_UMI_min=('pooled_cell_median_UMI','min'),
        pooled_cell_median_UMI_max=('pooled_cell_median_UMI','max'),
        actual_mean_UMI_mean=('mean_UMI','mean'),actual_mean_UMI_SD=('mean_UMI','std')).reset_index()
    table=table.merge(umi,on='dataset_id',validate='many_to_one')
    table['planned_cells']=256*table.S_cells_per_donor
    table['prep_cost_primary_EUR']=256*table.S_cells_per_donor*A
    table['sequencing_cost_primary_EUR']=table.planned_read_pairs*B
    table['donors']=256
    table['resource_cost_note']='Planned effective-cell allocation; historical raw read totals unavailable.'
    table.to_csv(OUT/'TABLE_S4_COST_AND_RESOURCES.csv',index=False)
    # Pilot and Full resources can be measured exactly from the immutable QC
    # checkpoint. Do not infer historical raw GEX reads from molecular counts.
    target=pd.read_csv(OUT/'TARGET_DONORS.csv',dtype={'donor_id':str})
    qc=np.load(OUT/'qc/PRE_FILTER_CELL_METRICS.npz',allow_pickle=False)
    donor=qc['donor_ids'].astype(str);values=qc['total_counts'].astype(np.int64)
    reference=[]
    for name,ids in [('Pilot',target.loc[target.role.eq('pilot'),'donor_id']),('Full',target.donor_id)]:
        keep=np.isin(donor,ids.astype(str));v=values[keep]
        selected=target[target.donor_id.isin(ids)]
        assert len(v)==int(selected.n_primary_cells.sum())
        reference.append(dict(design=name,donors=len(ids),actual_cells=len(v),
            cells_per_donor_median=float(selected.n_primary_cells.median()),
            cells_per_donor_min=int(selected.n_primary_cells.min()),cells_per_donor_max=int(selected.n_primary_cells.max()),
            pooled_cell_median_UMI=float(np.median(v)),actual_mean_UMI=float(v.mean()),
            planned_GEX_read_pairs_per_cell=np.nan,planned_total_GEX_read_pairs=np.nan,modeled_cost_EUR=np.nan,
            realization_scope='Frozen full-depth cells; historical raw read totals unavailable'))
    primary_row=table[table.role.eq('primary_cost_optimum')].iloc[0]
    first=physical[physical.dataset_id.eq(primary_row.dataset_id)&physical['repeat'].eq(0)].iloc[0]
    reference.insert(1,dict(design='Selected',donors=256,actual_cells=int(primary_row.actual_cells),
        cells_per_donor_median=int(primary_row.S_cells_per_donor),
        cells_per_donor_min=int(target.n_primary_cells.clip(upper=primary_row.S_cells_per_donor).min()),
        cells_per_donor_max=int(primary_row.S_cells_per_donor),
        pooled_cell_median_UMI=float(first.pooled_cell_median_UMI),actual_mean_UMI=float(first.mean_UMI),
        planned_GEX_read_pairs_per_cell=float(primary_row.R_read_pairs_per_cell),
        planned_total_GEX_read_pairs=float(primary_row.planned_read_pairs),modeled_cost_EUR=float(primary_row.cost_EUR),
        realization_scope='Prespecified repeat 0; all three repeats supplied in REALIZED_RESOURCES_ALL_REPEATS.csv'))
    pd.DataFrame(reference).to_csv(OUT/'TABLE_S4_PILOT_SELECTED_FULL.csv',index=False)
    oldcost=float(designs[designs.role.eq('old_reference')].cost_EUR.iloc[0])
    opt=designs[designs.role.eq('primary_cost_optimum')].iloc[0]
    report=dict(status='ALL_DESIGNS_REPORTED',primary_dataset_id=opt.dataset_id,
        new_modeled_cost_EUR=float(opt.cost_EUR),old_modeled_cost_EUR=oldcost,
        relative_cost_reduction=1-float(opt.cost_EUR)/oldcost,
        scope='Standardized allocated preparation+GEX costs; not actual procurement or complete experiment invoices',
        Full_total_reads_available=False,Full_exact_historical_monetary_reduction_not_claimed=True,
        Full_preparation_only_reference_lower_bound_EUR=1208030*A,
        Full_reference_to_selected_cost_ratio_lower_bound=1208030*A/float(opt.cost_EUR),
        Full_bound_scope='Algebraic bound under the same standardized per-effective-cell accounting; not historical expenditure')
    if (OUT/'ALL_DESIGN_RESULTS.csv').exists():
        result=pd.read_csv(OUT/'ALL_DESIGN_RESULTS.csv')
        primary=result[result.role.eq('primary_cost_optimum')].iloc[0]
        report.update(primary_DE_recovery_mean=float(primary.recovery_mean),primary_DE_recovery_SD=float(primary.recovery_SD),
            original_DE_recovery_mean=float(result[result.role.eq('old_reference')].recovery_mean.iloc[0]))
    json_out(OUT/'RESULTS_SUMMARY.json',report)

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['points','de','tables'],required=True);a=p.parse_args()
    {'points':point_sentinels,'de':summarize_de,'tables':finalize_tables}[a.stage]()

if __name__=='__main__':main()
