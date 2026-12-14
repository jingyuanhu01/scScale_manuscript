#!/usr/bin/env python3
"""Publish all twenty repeats and remove only the cost subplot from Panel D."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from datetime import datetime,timezone
import hashlib,inspect,json,re,shutil,subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import revise_sle_cost_contours_multimetric as oldplot
import convert_sle_reference_costs_usd as currency
from extend_sle_twenty_repeats import OUT as DATA,OLD,FULL,PRIMARY,NREPS,MAP

ROOT=currency.ROOT
SOURCE=currency.OUT
OUT=ROOT/'scinfodesign/outputs/314_sle_USD_twenty_repeats'
FIG=OUT/'figures'
ORDER=oldplot.ORDER
COLORS=oldplot.COLORS
EP=oldplot.EP
SPECS=oldplot.SPECS
LABELS=oldplot.LABELS

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def prepare():
    assert json.loads((DATA/'PIPELINE_COMPLETE.json').read_text())['status']=='PASS'
    assert json.loads((DATA/'ANALYSIS_STATUS.json').read_text())['cell_repeats']==20
    OUT.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
    for name in ['COST_MODEL_LOCK_USD.json','CURRENCY_CONVERSION.json','THRESHOLD_DESIGNS.csv',
        'THREE_DESIGNS_AND_PREDICTED_RETENTION.csv','MAIN_FEASIBLE_COST_FRONTIER.csv','NEAR_OPTIMAL_COST_FRONTIER_BANDS.csv',
        'THRESHOLD_GRID_RESULTS_THREE_REPEATS.csv','PRICE_SENSITIVITY_RESULTS_THREE_REPEATS.csv',
        'TARGET_DONORS.csv','DISPLAY_METRIC_PLAN.json']:
        src=SOURCE/name
        if not src.exists() and name=='DISPLAY_METRIC_PLAN.json':src=ROOT/'scinfodesign/outputs/311_sle_cost_contours_multimetric'/name
        shutil.copy2(src,OUT/name)
    shutil.copytree(SOURCE/'provenance',OUT/'provenance',dirs_exist_ok=True)
    plan=json.loads((OUT/'DISPLAY_METRIC_PLAN.json').read_text())
    plan.update(repeats=20,scope='D: six metric families only; cost composition retained in Table S4',
        metric_definitions_unchanged_from_ten_repeat_display=True,
        extension_requested_after_ten_repeat_results_observed=True,
        all_twenty_repeats_included=True)
    (OUT/'DISPLAY_METRIC_PLAN.json').write_text(json.dumps(plan,indent=2)+'\n')
    d=pd.read_csv(OUT/'THREE_DESIGNS_AND_PREDICTED_RETENTION.csv').set_index('strategy').loc[ORDER].reset_index()
    de=pd.read_csv(DATA/'DE_METRICS_ALL_TWENTY_REPEATS.csv')
    df=de[de.dataset_id.isin(d.dataset_id)].copy()
    assert len(df)==60 and df.n_full_discoveries.eq(502).all()
    assert df.groupby('dataset_id')['repeat'].apply(lambda v:set(v)==set(range(20))).all()
    df['strategy']=df.dataset_id.map(d.set_index('dataset_id').strategy)
    df.to_csv(OUT/'ALL_DE_METRICS.csv',index=False)
    effects=pd.read_csv(DATA/'BIOLOGICAL_SENTINEL_EFFECTS.csv')
    effects=effects[effects.weighting.eq('fixed_Full_donor_weights')&effects.stratum.isin(['meta_IVW','meta_FisherZ'])].copy()
    assert len(effects)==560
    full=effects[effects.dataset_id.eq(FULL)][['repeat','endpoint_id','estimate']].rename(columns={'estimate':'Full_estimate'})
    effects=effects[effects.dataset_id.isin(d.dataset_id)].merge(full,on=['repeat','endpoint_id'],validate='many_to_one')
    effects['absolute_error']=abs(effects.estimate-effects.Full_estimate)
    effects['strategy']=effects.dataset_id.map(d.set_index('dataset_id').strategy)
    effects.to_csv(OUT/'ALL_CLINICAL_EFFECTS_AND_ERRORS.csv',index=False)
    info=pd.read_csv(DATA/'INFORMATION_AND_FIXED_SCORE_METRICS.csv')
    info=info[info.dataset_id.isin(d.dataset_id)].copy();assert len(info)==240
    info['strategy']=info.dataset_id.map(d.set_index('dataset_id').strategy)
    info['absolute_relative_information_deviation']=abs(info.observed_retention_vs_Full-1)
    info.to_csv(OUT/'ALL_INFORMATION_AND_AUC_METRICS.csv',index=False)
    records=[]
    for row in df.itertuples():
        e=effects[effects.dataset_id.eq(row.dataset_id)&effects['repeat'].eq(row.repeat)].set_index('endpoint_id')
        assert set(e.index)==set(EP)
        vals={'DE_recovery':100*row.retention_fraction,'DE_effect_error':row.logFC_NRMSE_strict,
            'abundance_effect_error':100*e.loc[EP[:3],'absolute_error'].mean(),
            'IFN_effect_error':e.loc[EP[3:5],'absolute_error'].mean(),
            'IFN_association_error':e.loc[EP[5:],'absolute_error'].mean(),
            'information_error':100*info.loc[info.dataset_id.eq(row.dataset_id)&info['repeat'].eq(row.repeat),
                'absolute_relative_information_deviation'].mean()}
        records.extend(dict(dataset_id=row.dataset_id,strategy=row.strategy,repeat=row.repeat,metric=k,value=v) for k,v in vals.items())
    raw=pd.DataFrame(records);assert len(raw)==360
    raw.to_csv(OUT/'MULTIMETRIC_PER_REPEAT.csv',index=False)
    summary=raw.groupby(['metric','strategy'],sort=False).value.agg(['mean','std','min','max','count']).reset_index()
    # A strict metric unavailable in any repeat is never silently averaged
    # over an outcome-dependent subset. Individual values remain reported.
    summary.loc[summary['count'].ne(20),['mean','std']]=np.nan
    summary['direction']=summary.metric.map({x:z for x,y,z in SPECS})
    summary.to_csv(OUT/'MULTIMETRIC_MEAN_SD.csv',index=False)
    old=pd.read_csv(SOURCE/'MULTIMETRIC_PER_REPEAT.csv')
    replay=raw[raw['repeat'].lt(10)].merge(old,on=['dataset_id','strategy','repeat','metric'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(replay)==180
    np.testing.assert_allclose(replay.value_new,replay.value_old,rtol=1e-12,atol=1e-12,equal_nan=True)
    print(summary.to_string(index=False),flush=True)
    return d,df,effects,info,raw,summary

def resources(d):
    f=pd.read_csv(DATA/'DATASET_REALIZATION_BY_DONOR.csv',dtype={'donor_id':str})
    target=pd.read_csv(OUT/'TARGET_DONORS.csv',dtype={'donor_id':str})
    f=f.merge(target[['donor_id','disease','ancestry','dominant_processing_cohort']],on='donor_id',validate='many_to_one')
    f=f.merge(d[['dataset_id','strategy','S_cells_per_donor','U_UMI_per_cell','R_read_pairs_per_cell']],on='dataset_id',validate='many_to_one')
    assert len(f)==3*20*256 and not f.duplicated(['dataset_id','repeat','donor_id']).any()
    f['disease_label']=np.where(f.disease.eq('systemic lupus erythematosus'),'SLE','Healthy')
    f['achieved_to_target_percent']=100*f.achieved_mean_UMI/f.target_U
    f.to_csv(OUT/'DONOR_RESOURCE_ATTAINMENT_ALL_REPEATS.csv',index=False)
    donors=f.groupby(['dataset_id','strategy','donor_id','disease_label','ancestry']).agg(
        actual_mean_UMI=('achieved_mean_UMI','mean'),target_mean_UMI=('target_U','first'),
        attainment_percent=('achieved_to_target_percent','mean'),attainment_min=('achieved_to_target_percent','min'),
        attainment_max=('achieved_to_target_percent','max'),under_depth_fraction=('under_depth','mean'),cells=('cells','first')).reset_index()
    donors.to_csv(OUT/'DONOR_RESOURCE_ATTAINMENT.csv',index=False)
    f.groupby(['dataset_id','strategy','repeat','disease_label','ancestry']).agg(n_donors=('donor_id','size'),
        under_depth_donors=('under_depth','sum'),under_cells=('under_cell_capacity','sum'),
        achieved_UMI_mean=('achieved_mean_UMI','mean'),target_UMI=('target_U','first')).reset_index().to_csv(
            OUT/'RESOURCE_SHORTFALL_BY_DISEASE_ANCESTRY.csv',index=False)
    pooled=pd.read_csv(DATA/'POOLED_CELL_UMI_METRICS.csv')
    summary=f.groupby(['dataset_id','strategy','repeat']).agg(donors=('donor_id','nunique'),actual_cells=('cells','sum'),
        under_depth_donors=('under_depth','sum'),under_cell_donors=('under_cell_capacity','sum')).reset_index()
    summary=summary.merge(pooled,on=['dataset_id','repeat'],validate='one_to_one')
    summary['actual_UMI_total_to_planned_target_fraction']=summary.total_UMI/(
        summary.dataset_id.map(d.set_index('dataset_id').U_UMI_per_cell)*256*
        summary.dataset_id.map(d.set_index('dataset_id').S_cells_per_donor))
    assert len(summary)==60 and summary.donors.eq(256).all()
    summary.to_csv(OUT/'RESOURCE_ATTAINMENT_TWENTY_REPEATS.csv',index=False)
    return donors,summary

def panel_d(raw,summary):
    w,h=800,240;fig=plt.figure(figsize=(w/72,h/72))
    positions=[(59,147),(322,147),(585,147),(59,40),(322,40),(585,40)]
    for (metric,label,direction),(left,bottom) in zip(SPECS,positions):
        ax=fig.add_axes([left/w,bottom/h,195/w,67/h])
        for j,strategy in enumerate(ORDER):
            f=raw[raw.metric.eq(metric)&raw.strategy.eq(strategy)].sort_values('repeat')
            s=summary[summary.metric.eq(metric)&summary.strategy.eq(strategy)].iloc[0]
            if np.isfinite(s['mean']):
                ax.bar(j,s['mean'],width=.52,color=COLORS[strategy],alpha=.78)
                ax.errorbar(j,s['mean'],yerr=s['std'],fmt='none',c='#333',capsize=3,lw=.9,zorder=4)
            else:ax.text(j,.8,f'Unavailable\n{20-int(s["count"])}/20',ha='center',transform=ax.get_xaxis_transform(),fontsize=8)
            ax.scatter(j+np.linspace(-.16,.16,len(f)),f.value,s=9,c='#333',alpha=.5,zorder=3,linewidths=0)
        ax.set_title(label,fontsize=10.5,pad=6)
        ax.set_xticks(range(3),ORDER);ax.set_xlim(-.55,2.55)
        finite=raw.loc[raw.metric.eq(metric),'value'].dropna()
        top=float(finite.max())*1.17 if len(finite) else 1.
        if metric=='DE_recovery':top=100;ax.set_yticks([0,50,100])
        else:ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax.set_ylim(0,top);oldplot.clean_axis(ax);ax.tick_params(labelsize=9)
    oldplot.save(fig,'Panel_D_six_metrics')

def supplements(effects,info,donors):
    source=inspect.getsource(oldplot.supplemental).replace('np.linspace(-.12,.12,10)','np.linspace(-.12,.12,20)').replace(
        '10 repeats','20 repeats')
    namespace=dict(vars(oldplot));namespace.update(OUT=OUT,FIG=FIG)
    exec(compile(source,str(OUT/'supplemental_twenty_expanded.py'),'exec'),namespace)
    namespace['supplemental'](effects,info,donors)
    subprocess.run(['pdfunite',str(FIG/'Figure_S_all_clinical_effects.pdf'),str(FIG/'Figure_S_all_information_and_AUC.pdf'),
        str(FIG/'Figure_S_three_strategy_resource_attainment.pdf'),str(FIG/'Figure_S_SLE_all_endpoints_20repeats.pdf')],check=True)

def compose():
    layout=oldplot.plot.layout;layout.OUT=FIG;page=layout.Page(800,1100)
    for name,x,top,width,size in [
        ('Panel_A_workflow',75,12,650,(650,650*1514/7556)),
        ('Panel_B_retention_surfaces',15,150,350,(370,180)),
        ('Panel_C_minimum_cost',380,150,405,(400,180)),
        ('Panel_D_six_metrics',0,345,800,(800,240)),
        ('Panel_E_abundance_IFN',0,595,440,(440,280)),
        ('Panel_F_IFN_associations',445,595,350,(350,280)),
        ('Panel_G_recovery',0,890,800,(800,200))]:
        if name!='Panel_D_six_metrics':shutil.copy2(SOURCE/'figures'/f'{name}.pdf',FIG/f'{name}.pdf')
        page.place(FIG/f'{name}.pdf',x,top,width,size)
    shutil.copy2(SOURCE/'figures/Panel_A_original_source.png',FIG/'Panel_A_original_source.png')
    for x,y,l in LABELS:page.letter(x,y,l)
    page.tex=[x.replace(r'\fontsize{11}{13}',r'\fontsize{16}{18}') for x in page.tex]
    page.save('Figure_5_SLE_USD_20repeats')
    shutil.copy2(FIG/'Figure_5_SLE_USD_20repeats.png',FIG/'Figure_5_SLE_USD_20repeats_preview.png')
    subprocess.run(['pdftocairo','-png','-r','600','-singlefile',str(FIG/'Figure_5_SLE_USD_20repeats.pdf'),str(FIG/'Figure_5_SLE_USD_20repeats')],check=True)
    (FIG/'COMPOSITION_AUDIT.json').write_text(json.dumps(dict(page_size_bp=[800,1100],placements=page.records,
        panel_letters=LABELS,unchanged_panels=['A','B','C','E','F','G'],modified_panels=['D'],cost_subplot_removed=True),indent=2)+'\n')
    oldplot.export_ppt()
    ppt=OUT/'pptx/Figure_5_SLE_multimetric_editable_panels.pptx'
    ppt.rename(ppt.with_name('Figure_5_SLE_USD_20repeats_editable_panels.pptx'))

def tables(d,de,resource,info):
    avg=de.groupby('dataset_id').agg(recovery_mean=('retention_fraction','mean'),recovery_SD=('retention_fraction','std'),
        recovery_min=('retention_fraction','min'),recovery_max=('retention_fraction','max'),n_repeats=('repeat','nunique'),
        mean_recovered_associations=('n_retained','mean'),effect_NRMSE_mean=('logFC_NRMSE_strict','mean'),
        direction_agreement_min=('same_direction_fraction_fixed_denominator','min'),n_reference_associations=('n_full_discoveries','first')).reset_index()
    unavailable=de.loc[~np.isfinite(de.logFC_NRMSE_strict),'dataset_id'].unique()
    avg.loc[avg.dataset_id.isin(unavailable),'effect_NRMSE_mean']=np.nan
    real=resource.groupby('dataset_id').agg(actual_cells=('actual_cells','first'),donors=('donors','first'),
        achieved_mean_UMI_mean=('mean_UMI','mean'),pooled_median_UMI_min=('pooled_cell_median_UMI','min'),
        pooled_median_UMI_max=('pooled_cell_median_UMI','max'),under_depth_min=('under_depth_donors','min'),
        under_depth_max=('under_depth_donors','max'),under_cells=('under_cell_donors','max'),
        attained_molecule_fraction_mean=('actual_UMI_total_to_planned_target_fraction','mean')).reset_index()
    tab=d.merge(avg,on='dataset_id',validate='one_to_one').merge(real,on='dataset_id',validate='one_to_one')
    tab['planned_cells']=256*tab.S_cells_per_donor
    tab.to_csv(OUT/'TABLE_S4_MAIN_DESIGNS_TWENTY_REPEATS.csv',index=False)
    tab.to_csv(OUT/'MAIN_DESIGN_RESULTS_TWENTY_REPEATS.csv',index=False)
    pilot=pd.read_csv(SOURCE/'TABLE_S4_PILOT_SELECTED_FULL.csv')
    pilot.realization_scope=pilot.realization_scope.str.replace('all ten repeats','all twenty repeats',regex=False).str.replace(
        'RESOURCE_ATTAINMENT_BY_DESIGN_REPEAT.csv','RESOURCE_ATTAINMENT_TWENTY_REPEATS.csv',regex=False)
    pilot.to_csv(OUT/'TABLE_S4_PILOT_SELECTED_FULL.csv',index=False)
    lines=[r'\begin{table}[htbp]\centering\small',
        r'\caption{The selected SLE design and two allocations at the same planned reference cost. Costs are USD for 256 donors, converted at USD 1.1827 per EUR (2021 annual average); recovery is mean and SD across twenty repeats of 502 fixed associations. Monetary amounts are rounded to the nearest dollar.}',
        r'\label{tab:sle-cost-designs}\begin{tabular}{lrrrrrr}\hline',
        r'Design & Cells/donor & Pairs/cell & Preparation & Sequencing & Total & Recovery (\%) \\\hline']
    for row in tab.set_index('strategy').loc[ORDER].itertuples():
        lines.append(f'{row.Index} & {row.S_cells_per_donor:,.0f} & {row.R_read_pairs_per_cell:,.0f} & {row.prep_cost_USD:,.0f} & {row.sequencing_cost_USD:,.0f} & {row.cost_USD:,.0f} & '+
            f'${100*row.recovery_mean:.1f}\\pm{100*row.recovery_SD:.1f}$ '+r'\\')
    lines.append(r'\hline\end{tabular}\end{table}')
    (OUT/'Table_S4_USD.tex').write_text('\n'.join(lines)+'\n')
    summary=info.groupby(['dataset_id','mode']).agg(n_repeats=('repeat','nunique'),
        observed_RI_proxy_mean=('observed_RI_infinity_normalized_proxy','mean'),observed_RI_proxy_SD=('observed_RI_infinity_normalized_proxy','std'),
        observed_retention_vs_Full_mean=('observed_retention_vs_Full','mean'),observed_retention_vs_Full_SD=('observed_retention_vs_Full','std'),
        fixed_pilot_score_AUC_mean=('fixed_pilot_score_AUC','mean'),fixed_pilot_score_AUC_SD=('fixed_pilot_score_AUC','std')).reset_index()
    rawinfo=pd.read_csv(DATA/'INFORMATION_AND_FIXED_SCORE_METRICS.csv')
    full=rawinfo[rawinfo.dataset_id.eq(FULL)&rawinfo['repeat'].eq(0)].set_index('mode')
    for i,r in summary.iterrows():
        key='predicted_RI_'+r['mode']
        summary.loc[i,'planned_model_RI']=d.set_index('dataset_id').loc[r.dataset_id,key]
        summary.loc[i,'planning_requirement']=.75 if r['mode']=='global' else .60
        summary.loc[i,'Full_observed_RI_proxy']=full.loc[r['mode'],'observed_RI_infinity_normalized_proxy']
    summary.to_csv(OUT/'TABLE_S6_INFORMATION_TWENTY_REPEATS_SUMMARY.csv',index=False)
    info.to_csv(OUT/'TABLE_S6_INFORMATION_TWENTY_REPEATS_DETAIL.csv',index=False)
    for name in ['PAIRED_RECOVERY_CONTRASTS.csv','PAIRED_RECOVERY_DIFFERENCES.csv',
        'INFORMATION_PAIRED_INTERVALS.csv','BIOLOGICAL_RETENTION_PAIRED_INTERVALS.csv',
        'BIOLOGICAL_SENTINEL_EFFECTS_LEGACY_WEIGHTS.csv','FIRST_TEN_POINT_REPLAY_AUDIT.json',
        'TWENTY_REPEAT_EXTENSION_LOCK.json','MATERIALIZER_CHANGE_AUDIT.json','CHECKPOINT_PREFIX_REUSE_AUDIT.json',
        'INTERVAL_REUSE_VALIDATION.json','DE_SUMMARY_AUDIT.json']:
        shutil.copy2(DATA/name,OUT/name)
    paired=pd.read_csv(OUT/'INFORMATION_PAIRED_INTERVALS.csv')
    paired=paired.rename(columns={c:c.replace('_from_original','_from_RMT') for c in paired.columns})
    paired['comparison_reference_dataset_id']=PRIMARY
    paired.to_csv(OUT/'INFORMATION_PAIRED_INTERVALS.csv',index=False)
    equivalence=json.loads((DATA/'PERFORMANCE_EQUIVALENCE.json').read_text())
    equivalence.pop('all_six_datasets_checked',None)
    equivalence.update(n_datasets_checked=4,all_current_allocations_and_Full_checked=True)
    (OUT/'PERFORMANCE_EQUIVALENCE_CURRENT_SCOPE.json').write_text(json.dumps(equivalence,indent=2)+'\n')
    shutil.copytree(DATA/'source_snapshot',OUT/'source_snapshot',dirs_exist_ok=True)
    amendment=DATA/'parallel_bootstraps/EXECUTION_ONLY_AMENDMENT.json'
    if amendment.exists():
        shutil.copy2(amendment,OUT/'EXECUTION_ONLY_AMENDMENT.json')
        for source in [Path(__file__).with_name('parallel_sle_twenty_bootstraps.py'),
            DATA/'parallel_bootstraps/interval_summary_original_block.py',
            DATA/'parallel_bootstraps/worker_0/source_snapshot/bootstrap_subset_expanded.py']:
            shutil.copy2(source,OUT/'source_snapshot'/source.name)
    rows=pd.read_csv(DATA/'DE_ASSOCIATIONS_ALL_TWENTY_REPEATS.csv');rows=rows[rows.dataset_id.isin(d.dataset_id)]
    rows.to_csv(OUT/'DE_ASSOCIATIONS_ALL_TWENTY_REPEATS.csv',index=False)
    for group in ['module','cell_type','ancestry']:
        rows.groupby(['dataset_id','repeat',group],dropna=False).agg(n_reference=('reference_id','size'),
            n_recovered=('retained','sum'),recovery=('retained','mean'),n_estimable=('estimable','sum')).reset_index().to_csv(
                OUT/f'DE_RECOVERY_BY_{group.upper()}_TWENTY_REPEATS.csv',index=False)
    return tab

def clinical_summary(d):
    bio=pd.read_csv(DATA/'BIOLOGICAL_SENTINEL_EFFECTS_LEGACY_WEIGHTS.csv')
    bio=bio[bio.stratum.isin(['meta_IVW','meta_FisherZ'])]
    selected=bio[bio.dataset_id.eq(PRIMARY)].copy()
    full=bio[bio.dataset_id.eq(FULL)&bio['repeat'].eq(0)].set_index('endpoint_id').estimate
    selected['Full_estimate']=selected.endpoint_id.map(full)
    selected['direction_preserved']=np.sign(selected.estimate)==np.sign(selected.Full_estimate)
    selected.to_csv(OUT/'PRIMARY_BIOLOGICAL_EFFECTS_TWENTY_REPEATS.csv',index=False)
    s=selected.groupby('endpoint_id').agg(mean_estimate=('estimate','mean'),SD=('estimate','std'),
        estimate_min=('estimate','min'),estimate_max=('estimate','max'),Full_estimate=('Full_estimate','first'),
        directions_preserved=('direction_preserved','sum'),n_repeats=('repeat','nunique'),p_min=('p','min'),p_max=('p','max')).reset_index()
    s.to_csv(OUT/'BIOLOGY_TWENTY_REPEAT_SUMMARY.csv',index=False)
    return s

def documents(tab,clinical,summary):
    caption=(SOURCE/'Figure_5_caption.tex').read_text();start=caption.index(r'\textbf{(D)}');end=caption.index(r'\textbf{(E)}')
    caption=caption[:start]+r'''\textbf{(D)} Six Full-reference comparisons at the same planned cost of USD 19,547.59 (mean and SD across 20 sampling repeats; points show individual repeats); arrows indicate the favorable direction, and clinical-effect errors use fixed Full-donor weights (STAR Methods).
'''+caption[end:]
    (OUT/'Figure_5_caption.tex').write_text(caption)
    methods=(SOURCE/'Methods_USD.tex').read_text().replace('ten repeats','twenty repeats').replace('Ten sampling repeats','Twenty sampling repeats').replace(
        'the same ten\nsampling repeats','the same twenty\nsampling repeats').replace('$r=0,\\ldots,9$','$r=0,\\ldots,19$').replace('$t_9$','$t_{19}$').replace(
        'averages ten\nsamplings','averages twenty\nsamplings').replace('the ten-repeat main comparison','the twenty-repeat main comparison')
    methods+='\n'+r'''The first ten realizations and their original results were retained, and
ten additional realizations continued the existing seed rule. The extension
was requested after the ten-repeat results had been observed; all twenty
repeats were included without changing resource allocations, thresholds,
gene families, covariates, weights or statistical decisions.
Previously computed bootstrap draws for the first ten realizations were
reused after an exact replay check, and the additional realizations used
the same 1,000-draw procedure.
'''
    (OUT/'Methods_USD.tex').write_text(methods)
    results=(SOURCE/'Results_USD.tex').read_text()
    means=tab.set_index('strategy')
    for name,old in [('RMT',r'76.1 $\pm$ 1.5\%'),('Deeper',r'71.4 $\pm$ 1.0\%'),('More cells',r'50.9 $\pm$ 0.9\%')]:
        r=means.loc[name];results=results.replace(old,f'{100*r.recovery_mean:.1f} $\\pm$ {100*r.recovery_SD:.1f}\\%')
    results=results.replace('Across ten repeats','Across twenty repeats')
    if not clinical.directions_preserved.eq(20).all():
        results=results.replace('All seven prespecified clinical effect directions were preserved in every repeat',
            'Clinical effect directions and their repeat-specific estimates are reported separately')
    r=means.loc['RMT']
    results=results.replace('76--80 donors',f'{int(r.under_depth_min)}--{int(r.under_depth_max)} donors')
    results=results.replace('averaged 1,954 UMIs',f'averaged {r.achieved_mean_UMI_mean:,.0f} UMIs')
    # Cost decomposition remains in the table, so the Results budget sentence
    # references C and Table S4; D is referenced for biological comparisons.
    results=results.replace(r'(Figure~\ref{fig51}C,D; Table',r'(Figure~\ref{fig51}C; Table')
    (OUT/'Results_USD.tex').write_text(results)
    shutil.copy2(SOURCE/'cost_references.bib',OUT/'cost_references.bib')
    header=['# SLE：美元版，20次重复，Panel D仅保留六项指标','',
        '主图D的费用拆分子图已删除；六项评价按两行三列放大。费用明细保留Table S4。',
        'RMT、Deeper、More cells的计划参考成本均为US$19,547.59。信息模型、价格比例、汇率、三种分配、256位供体和QC/统计规则未改变。',
        '原10次抽样及结果保留，按原种子规则补做第11–20次；不挑选种子或调整参数来改善结果。',
        '主图D：全部20次的均值、样本SD和每次结果；E/F临床图及G的24个条目仍为预设第1次。要求网格和价格敏感性仍是原3次，不标成20次。',
        '主图A、B、C、E、F、G的内容保持不变。补充图的临床效应、信息/AUC和资源达到情况均更新为20次。',
        '每次仍使用原1000次疾病×祖源分层配对供体bootstrap；抽样SD和条件Monte Carlo区间不能当成独立队列不确定性或等效证据。',
        '同预算是计划参考预算，原始分子深度上限会造成实际资源短缺。比较不支持所有生物指标均最好或全部实际信息要求均达标的结论。','',
        '| 指标 | RMT | Deeper | More cells |','| --- | ---: | ---: | ---: |']
    for metric,label,direction in SPECS:
        part=summary[summary.metric.eq(metric)].set_index('strategy')
        header.append('| '+label+' | '+' | '.join(f'{part.loc[n,"mean"]:.4f} ± {part.loc[n,"std"]:.4f}' for n in ORDER)+' |')
    header.extend(['','文件：figures/Figure_5_SLE_USD_20repeats.pdf、pptx/Figure_5_SLE_USD_20repeats_editable_panels.pptx、Results_USD.tex、Methods_USD.tex、Table_S4_USD.tex、Figure_5_caption.tex。',
        '细胞丰度和IFN差异的跨设计误差采用既有固定Full权重评价；E/F仍展示原先的按各方案细胞数加权的第1次临床图。两种权重定义明确分开。',
        '既有完整历史结果保留于308/309；当前主图只展示三种既定方案。费用来源、美元换算口径见CURRENCY_CONVERSION.json和COST_MODEL_LOCK_USD.json。',''])
    (OUT/'README_CN.md').write_text('\n'.join(header))

def audit_and_package(d,raw):
    assert len(raw)==360 and raw.groupby(['strategy','metric'])['repeat'].nunique().eq(20).all()
    for name in ['A_workflow','B_retention_surfaces','C_minimum_cost','E_abundance_IFN','F_IFN_associations','G_recovery']:
        assert sha(FIG/f'Panel_{name}.pdf')==sha(SOURCE/'figures'/f'Panel_{name}.pdf')
    model=json.loads((ROOT/'scinfodesign/outputs/306_sle_cost_update_protocol/FROZEN_INFORMATION_MODEL_AUDIT.json').read_text())
    for entry in model['source_files'].values():assert sha(Path(entry['path']))==entry['sha256']
    rows=pd.read_csv(OUT/'DE_ASSOCIATIONS_ALL_TWENTY_REPEATS.csv')
    assert len(rows)==60*502 and not rows.duplicated(['dataset_id','repeat','reference_id']).any()
    for (dataset,rep),f in rows.groupby(['dataset_id','repeat']):
        assert len(f)==502
        recovered=f.estimable&f.FDR.lt(.05)&f.logFC.abs().gt(.5)&(np.sign(f.logFC)==np.sign(f.full_logFC))
        np.testing.assert_array_equal(recovered,f.retained)
        actual=raw[raw.dataset_id.eq(dataset)&raw['repeat'].eq(rep)].set_index('metric').value
        np.testing.assert_allclose(actual.DE_recovery,100*recovered.sum()/502,atol=1e-10)
        expected=np.sqrt(np.sum((f.logFC-f.full_logFC)**2)/np.sum(f.full_logFC**2)) if f.estimable.all() else np.nan
        np.testing.assert_allclose(actual.DE_effect_error,expected,atol=1e-12,equal_nan=True)
    protocol=json.loads((DATA/'PROTOCOL_LOCK.json').read_text())
    assert protocol['cell_order_seeds']==[20260822+100000*r for r in range(20)]
    with np.load(OLD/'PAIRED_DONOR_BOOTSTRAP_REPEAT_0.npz') as z:reference_indices=z['indices']
    for rep in range(20):
        with np.load(DATA/f'PAIRED_DONOR_BOOTSTRAP_REPEAT_{rep}.npz') as z:
            np.testing.assert_array_equal(z['indices'],reference_indices)
            assert z['indices'].shape==(1000,256)
    fx=json.loads((OUT/'CURRENCY_CONVERSION.json').read_text())['rate_USD_per_EUR']
    np.testing.assert_allclose(d.cost_USD,256*d.S_cells_per_donor*(currency.A+currency.B*d.R_read_pairs_per_cell),atol=1e-8)
    text=subprocess.check_output(['pdftotext',str(FIG/'Panel_D_six_metrics.pdf'),'-'],text=True)
    assert not any(v in text for v in ['Preparation','Sequencing','Reference cost','Middle'])
    with ZipFile(OUT/'pptx/Figure_5_SLE_USD_20repeats_editable_panels.pptx') as z:assert z.testzip() is None
    check=OUT/'manuscript_check';check.mkdir(exist_ok=True)
    tex=(SOURCE/'manuscript_check/check.tex').read_text().replace('Figure_5_SLE_USD.pdf','Figure_5_SLE_USD_20repeats.pdf')
    (check/'check.tex').write_text(tex)
    for i in range(2):
        p=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','check.tex'],cwd=check,capture_output=True,text=True)
        (check/f'pass_{i}.log').write_text(p.stdout+p.stderr);assert p.returncode==0,p.stdout[-1800:]
    assert 'undefined' not in (check/'check.log').read_text().lower()
    audit=dict(status='PASS',completed_at_utc=datetime.now(timezone.utc).isoformat(),n_strategies=3,n_repeats=20,
        new_repeats_per_strategy=10,first_ten_results_preserved=True,model_prices_designs_QC_and_statistical_rules_changed=False,
        sampling_seed_rule_unchanged=True,all_20_repeats_reported=True,source_depth_caps_retained=True,
        main_D_cost_subplot_removed=True,cost_breakdown_retained_in_Table_S4=True,n_main_metrics=6,
        common_planned_cost_USD=float(d.cost_USD.iloc[0]),FX_USD_per_EUR=fx,primary_clinical_and_example_repeat=0,
        grid_and_price_sensitivity_repeats=3,unchanged_main_panels=['A','B','C','E','F','G'],
        independent_recovery_and_NRMSE_checks=60,paired_bootstrap_index_checks=20,
        main_PDF_sha256=sha(FIG/'Figure_5_SLE_USD_20repeats.pdf'),manuscript_compile='PASS')
    (OUT/'PUBLICATION_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    for p in [Path(__file__),Path(currency.__file__)]:shutil.copy2(p,OUT/p.name)
    files=[p for p in OUT.rglob('*') if p.is_file() and p.suffix not in ['.zip','.log','.aux'] and p.name!='DELIVERY_SHA256.json']
    manifest={str(p.relative_to(OUT)):sha(p) for p in files}
    (OUT/'DELIVERY_SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    target=OUT/'SLE_USD_20repeats_publication_package.zip'
    with ZipFile(target,'w',ZIP_DEFLATED) as z:
        for p in files:z.write(p,str(p.relative_to(OUT)))
        z.write(OUT/'DELIVERY_SHA256.json','DELIVERY_SHA256.json')
    with ZipFile(target) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        for name,digest in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
    print(json.dumps(audit,indent=2),flush=True)

def main():
    oldplot.OUT=OUT;oldplot.FIG=FIG;oldplot.PREVIOUS=SOURCE
    oldplot.plot.OUT=OUT;oldplot.plot.FIG=FIG;oldplot.plot.style()
    d,de,effects,info,raw,summary=prepare();donors,resource=resources(d)
    panel_d(raw,summary);supplements(effects,info,donors);compose()
    tab=tables(d,de,resource,info);clinical=clinical_summary(d)
    documents(tab,clinical,summary);audit_and_package(d,raw)

if __name__=='__main__':main()
