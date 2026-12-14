#!/usr/bin/env python3
"""Split abundance-effect errors by the three frozen cell populations."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,json,shutil,subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import revise_sle_cost_contours_multimetric as plot

ROOT=plot.ROOT
SOURCE=ROOT/'scinfodesign/outputs/317_sle_panel_C_direct_labels'
OUT=ROOT/'scinfodesign/outputs/318_sle_population_specific_errors'
FIG=OUT/'figures'
POPULATIONS=[('BIO1_NAIVE_CD4','abundance_naive_CD4','Naive CD4 T'),
    ('BIO2_CLASSICAL_MONOCYTE','abundance_classical_mono','Classical monocytes'),
    ('BIO3_GZMH_CD8','abundance_GZMH_cyto_T','GZMH+ cytotoxic T')]
SPECS=[('DE_recovery','DE recovery (%) ↑','higher')]+[
    (key,name+'\nAbundance error (pp) ↓','lower') for ep,key,name in POPULATIONS]+[
    ('DE_effect_error','DE effect NRMSE ↓','lower'),('IFN_effect_error','IFN effect error ↓','lower'),
    ('IFN_association_error','IFN correlation error ↓','lower'),('information_error','Information deviation (%) ↓','lower')]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def data():
    original=pd.read_csv(SOURCE/'MULTIMETRIC_PER_REPEAT.csv')
    keep=[s for s,label,direction in SPECS if not s.startswith('abundance_')]
    raw=original[original.metric.isin(keep)].copy()
    effects=pd.read_csv(SOURCE/'ALL_CLINICAL_EFFECTS_AND_ERRORS.csv')
    parts=[]
    for endpoint,metric,name in POPULATIONS:
        e=effects[effects.endpoint_id.eq(endpoint)].copy()
        assert len(e)==60 and e.weighting.eq('fixed_Full_donor_weights').all() and e.stratum.eq('meta_IVW').all()
        np.testing.assert_allclose(e.absolute_error,abs(e.estimate-e.Full_estimate),atol=1e-12)
        f=e[['dataset_id','strategy','repeat']].copy();f['metric']=metric;f['value']=100*e.absolute_error
        parts.append(f)
    raw=pd.concat([raw]+parts,ignore_index=True)
    assert len(raw)==480 and not raw.duplicated(['dataset_id','repeat','metric']).any()
    assert raw.groupby(['strategy','metric'])['repeat'].apply(lambda s:set(s)==set(range(20))).all()
    summary=raw.groupby(['metric','strategy'],sort=False).value.agg(['mean','std','min','max','count']).reset_index()
    summary.loc[summary['count'].ne(20),['mean','std']]=np.nan
    summary['direction']=summary.metric.map({m:d for m,label,d in SPECS})
    raw.to_csv(OUT/'PANEL_D_EIGHT_METRICS_PER_REPEAT.csv',index=False)
    summary.to_csv(OUT/'PANEL_D_EIGHT_METRICS_MEAN_SD.csv',index=False)
    # Recombining the three cell populations must exactly reproduce the
    # previously shown aggregate; normalization/weighting never changes.
    combined=raw[raw.metric.str.startswith('abundance_')].groupby(['dataset_id','repeat']).value.mean()
    previous=original[original.metric.eq('abundance_effect_error')].set_index(['dataset_id','repeat']).value
    np.testing.assert_allclose(combined.sort_index(),previous.sort_index(),atol=1e-12,rtol=1e-12)
    print(summary[summary.metric.str.startswith('abundance_')].to_string(index=False),flush=True)
    return raw,summary

def draw(raw,summary):
    w,h=800,240;fig=plt.figure(figsize=(w/72,h/72))
    pop=raw[raw.metric.str.startswith('abundance_')]
    common_pop_top=float(np.ceil(pop.value.max()*1.15/.1)*.1)
    for index,(metric,label,direction) in enumerate(SPECS):
        left=46+index%4*199;bottom=142 if index<4 else 37
        ax=fig.add_axes([left/w,bottom/h,145/w,64/h])
        f=raw[raw.metric.eq(metric)]
        for j,name in enumerate(plot.ORDER):
            values=f[f.strategy.eq(name)].sort_values('repeat').value
            s=summary[summary.metric.eq(metric)&summary.strategy.eq(name)].iloc[0]
            if np.isfinite(s['mean']):
                ax.bar(j,s['mean'],width=.53,color=plot.COLORS[name],alpha=.78)
                ax.errorbar(j,s['mean'],yerr=s['std'],fmt='none',color='#333',capsize=2.5,lw=.8,zorder=4)
            ax.scatter(j+np.linspace(-.16,.16,20),values,s=7,color='#333',alpha=.5,zorder=3,linewidths=0)
        ax.set_title(label,fontsize=9.5,pad=5)
        ax.set_xticks(range(3),['RMT','Deeper','More\ncells']);ax.set_xlim(-.55,2.55)
        top=float(f.value.max()*1.17)
        if metric=='DE_recovery':top=100;ax.set_yticks([0,50,100])
        elif metric.startswith('abundance_'):
            top=common_pop_top;ax.set_yticks([0,top/2,top])
        else:ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax.set_ylim(0,top);plot.clean_axis(ax);ax.tick_params(labelsize=8)
    plot.save(fig,'Panel_D_population_errors')

def compose():
    audit=json.loads((SOURCE/'figures/COMPOSITION_AUDIT.json').read_text())
    layout=plot.plot.layout;layout.OUT=FIG;page=layout.Page(*audit['page_size_bp'])
    for i,rec in enumerate(audit['placements']):
        src=FIG/('Panel_D_population_errors.pdf' if i==3 else Path(rec['source']).name)
        page.place(src,rec['x'],rec['top'],rec['width'],(rec['width'],rec['height']))
    for x,y,letter in audit['panel_letters']:page.letter(x,y,letter)
    page.tex=[s.replace(r'\fontsize{11}{13}',r'\fontsize{16}{18}') for s in page.tex]
    page.save('Figure_5_SLE_USD_20repeats')
    shutil.copy2(FIG/'Figure_5_SLE_USD_20repeats.png',FIG/'Figure_5_SLE_USD_20repeats_preview.png')
    subprocess.run(['pdftocairo','-png','-r','600','-singlefile',str(FIG/'Figure_5_SLE_USD_20repeats.pdf'),str(FIG/'Figure_5_SLE_USD_20repeats')],check=True)
    audit.update(placements=page.records,unchanged_panels=['A','B','C','E','F','G'],modified_panels=['D'],main_D_subplots=8)
    (FIG/'COMPOSITION_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    plot.export_ppt()
    ppt=OUT/'pptx/Figure_5_SLE_multimetric_editable_panels.pptx'
    ppt.rename(ppt.with_name('Figure_5_SLE_USD_20repeats_editable_panels.pptx'))

def documentation(summary):
    caption=(SOURCE/'Figure_5_caption.tex').read_text().replace('Six Full-reference comparisons','Eight Full-reference comparisons').replace(
        'and clinical-effect errors use fixed Full-donor weights (STAR Methods).',
        'abundance-effect errors are shown separately for the three cell populations, and clinical-effect errors use fixed Full-donor weights (STAR Methods).')
    (OUT/'Figure_5_caption.tex').write_text(caption)
    methods=(SOURCE/'Methods_USD.tex').read_text().replace('The six descriptive comparisons','The eight descriptive comparisons')
    methods=methods.replace('Abundance, IFN-effect, and IFN-correlation errors are mean absolute deviations\nfrom the paired Full reference, averaged over three, two, and two prespecified\nendpoints, respectively. Abundance errors are expressed in percentage points.',
        'For each of the three cell populations, abundance-effect error is the absolute difference between the adjusted SLE effect in that design and the paired Full reference, expressed in percentage points. IFN-effect and IFN-correlation errors average absolute differences over their respective two prespecified endpoints.')
    methods+='\n'+r'''The three population-specific abundance errors in Figure~\ref{fig51}D
were computed from the same existing fixed-Full-weight estimates, rather than
refitting the models. Their per-repeat arithmetic mean reproduces the
previously reported aggregate abundance error; the original aggregate remains
available in the source tables. A common vertical scale is used for the three
abundance subplots.
'''
    (OUT/'Methods_USD.tex').write_text(methods)
    readme=(SOURCE/'README_CN.md').read_text()
    introduction='''# Panel D：分细胞群展示丰度效应误差

本版将原来三种细胞的平均Abundance error拆成三个小图：Naive CD4 T、Classical monocytes、GZMH+ cytotoxic T。主图D共八个小图，两行四列；三种丰度误差使用相同纵轴范围。每个误差为100×|β_SLE,design − β_SLE,Full|，单位为百分点。

全部使用已有20次重复的固定Full供体权重模型结果，不重新抽样、不拟合新模型。其余五个指标数值不变，原来的平均丰度误差仍保留在原始CSV中。

'''
    table=['| 细胞群 | RMT | Deeper | More cells |','| --- | ---: | ---: | ---: |']
    for endpoint,metric,name in POPULATIONS:
        s=summary[summary.metric.eq(metric)].set_index('strategy')
        table.append('| '+name+' | '+' | '.join(f'{s.loc[n,"mean"]:.3f} ± {s.loc[n,"std"]:.3f}' for n in plot.ORDER)+' |')
    (OUT/'README_CN.md').write_text(introduction+'\n'.join(table)+'\n\n## 原分析与图C说明（保留原六项汇总表供核对）\n\n'+readme)
    plan=json.loads((OUT/'DISPLAY_METRIC_PLAN.json').read_text())
    plan.update(scope='D: eight displayed endpoints; population-specific abundance effects',
        display_count=8,abundance_disaggregation_requested_by_user=True,
        clinical_model_or_data_changed=False,population_endpoint_ids=[p[0] for p in POPULATIONS])
    (OUT/'DISPLAY_METRIC_PLAN.json').write_text(json.dumps(plan,indent=2)+'\n')

def main():
    if OUT.exists():raise FileExistsError('Preserve previous publication versions')
    shutil.copytree(SOURCE,OUT,ignore=shutil.ignore_patterns('*.zip','*.log','*.aux'))
    plot.OUT=OUT;plot.FIG=FIG;plot.plot.OUT=OUT;plot.plot.FIG=FIG;plot.plot.style()
    raw,summary=data();draw(raw,summary);compose();documentation(summary)
    check=OUT/'manuscript_check'
    for _ in range(2):
        p=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','check.tex'],cwd=check,capture_output=True,text=True)
        assert p.returncode==0,p.stdout[-2000:]
    for p in SOURCE.glob('*.csv'):assert sha(p)==sha(OUT/p.name)
    for name in ['A_workflow','B_retention_surfaces','C_minimum_cost','E_abundance_IFN','F_IFN_associations','G_recovery']:
        assert sha(FIG/f'Panel_{name}.pdf')==sha(SOURCE/'figures'/f'Panel_{name}.pdf')
    audit=json.loads((SOURCE/'PUBLICATION_AUDIT.json').read_text())
    audit.update(main_PDF_sha256=sha(FIG/'Figure_5_SLE_USD_20repeats.pdf'),
        n_main_displayed_endpoints=8,modified_main_panels=['D'],unchanged_main_panels=['A','B','C','E','F','G'],
        abundance_errors_disaggregated=True,abundance_common_y_scale=True,
        population_estimates_unchanged=True,mean_recombines_to_original_aggregate=True,
        all_original_result_CSVs_byte_identical=True)
    (OUT/'PUBLICATION_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    shutil.copy2(__file__,OUT/Path(__file__).name)
    files=[p for p in OUT.rglob('*') if p.is_file() and p.suffix not in ['.zip','.log','.aux'] and p.name!='DELIVERY_SHA256.json']
    (OUT/'DELIVERY_SHA256.json').write_text(json.dumps({str(p.relative_to(OUT)):sha(p) for p in files},indent=2)+'\n')
    package=OUT/'SLE_USD_20repeats_population_errors_package.zip'
    with ZipFile(package,'w',ZIP_DEFLATED) as z:
        for p in files:z.write(p,str(p.relative_to(OUT)))
        z.write(OUT/'DELIVERY_SHA256.json','DELIVERY_SHA256.json')
    with ZipFile(package) as z:assert z.testzip() is None
    print('PASS population-specific abundance errors; twenty repeats and all model results unchanged.',flush=True)

if __name__=='__main__':main()
