#!/usr/bin/env python3
"""Move abundance-error comparisons to supplements; retain complete outcomes."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,json,shutil,subprocess
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import revise_sle_cost_contours_multimetric as plot

ROOT=plot.ROOT
SOURCE=ROOT/'scinfodesign/outputs/318_sle_population_specific_errors'
OUT=ROOT/'scinfodesign/outputs/319_sle_RNA_focused_main_panel'
FIG=OUT/'figures'
SPECS=[(m,label,d) for m,label,d in plot.SPECS if m!='abundance_effect_error']
POPS=[('abundance_naive_CD4','Naive CD4 T'),('abundance_classical_mono','Classical monocytes'),
      ('abundance_GZMH_cyto_T','GZMH+ cytotoxic T')]
LABELS=[(20,22,'A'),(20,163,'B'),(440,163,'C'),(20,357,'D'),(20,515,'E'),(465,515,'F'),(20,810,'G')]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def bars(ax,frame,summary,metric):
    for j,name in enumerate(plot.ORDER):
        f=frame[frame.metric.eq(metric)&frame.strategy.eq(name)].sort_values('repeat')
        s=summary[summary.metric.eq(metric)&summary.strategy.eq(name)].iloc[0]
        assert len(f)==20
        ax.bar(j,s['mean'],width=.53,color=plot.COLORS[name],alpha=.78)
        ax.errorbar(j,s['mean'],yerr=s['std'],fmt='none',c='#333',capsize=2.5,lw=.8,zorder=4)
        ax.scatter(j+np.linspace(-.16,.16,20),f.value,s=7,c='#333',alpha=.5,zorder=3,linewidths=0)
    ax.set_xticks(range(3),['RMT','Deeper','More\ncells']);ax.set_xlim(-.55,2.55)
    plot.clean_axis(ax);ax.tick_params(labelsize=8.5)

def figures():
    raw=pd.read_csv(SOURCE/'PANEL_D_EIGHT_METRICS_PER_REPEAT.csv')
    summary=pd.read_csv(SOURCE/'PANEL_D_EIGHT_METRICS_MEAN_SD.csv')
    main=raw[raw.metric.isin([s[0] for s in SPECS])].copy();assert len(main)==300
    main.to_csv(OUT/'PANEL_D_MAIN_PER_REPEAT.csv',index=False)
    summary[summary.metric.isin([s[0] for s in SPECS])].to_csv(OUT/'PANEL_D_MAIN_MEAN_SD.csv',index=False)
    fig=plt.figure(figsize=(800/72,145/72))
    for index,(metric,label,direction) in enumerate(SPECS):
        ax=fig.add_axes([(44+index*153)/800,32/145,124/800,78/145]);bars(ax,raw,summary,metric)
        ax.set_title(label,fontsize=9.2,pad=6)
        top=float(raw[raw.metric.eq(metric)].value.max()*1.17)
        if metric=='DE_recovery':top=100;ax.set_yticks([0,50,100])
        else:ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax.set_ylim(0,top)
    plot.save(fig,'Panel_D_RNA_comparisons')
    pop=raw[raw.metric.isin([p[0] for p in POPS])]
    pop.to_csv(OUT/'SUPPLEMENT_ABUNDANCE_ERRORS_PER_REPEAT.csv',index=False)
    summary[summary.metric.isin([p[0] for p in POPS])].to_csv(OUT/'SUPPLEMENT_ABUNDANCE_ERRORS_MEAN_SD.csv',index=False)
    fig=plt.figure(figsize=(800/72,185/72));top=float(np.ceil(pop.value.max()*1.15/.1)*.1)
    for index,(metric,label) in enumerate(POPS):
        ax=fig.add_axes([(64+index*258)/800,42/185,205/800,103/185]);bars(ax,raw,summary,metric)
        ax.set_title(label,fontsize=11,pad=8)
        ax.set_ylabel('Abundance effect error (pp)',fontsize=9.5)
        ax.set_ylim(0,top);ax.set_yticks([0,top/2,top]);ax.tick_params(labelsize=9)
    plot.save(fig,'Figure_S_abundance_effect_errors')
    subprocess.run(['pdfunite',str(FIG/'Figure_S_SLE_all_endpoints_20repeats.pdf'),
        str(FIG/'Figure_S_abundance_effect_errors.pdf'),str(FIG/'Figure_S_SLE_complete_comparisons_20repeats.pdf')],check=True)

def compose():
    original=json.loads((SOURCE/'figures/COMPOSITION_AUDIT.json').read_text())
    layout=plot.plot.layout;layout.OUT=FIG;page=layout.Page(800,1005)
    for index,rec in enumerate(original['placements']):
        src=FIG/('Panel_D_RNA_comparisons.pdf' if index==3 else Path(rec['source']).name)
        height=145 if index==3 else rec['height']
        top=rec['top']-(95 if index>=4 else 0)
        page.place(src,rec['x'],top,rec['width'],(rec['width'],height))
    for x,y,label in LABELS:page.letter(x,y,label)
    page.tex=[s.replace(r'\fontsize{11}{13}',r'\fontsize{16}{18}') for s in page.tex]
    page.save('Figure_5_SLE_USD_20repeats')
    shutil.copy2(FIG/'Figure_5_SLE_USD_20repeats.png',FIG/'Figure_5_SLE_USD_20repeats_preview.png')
    subprocess.run(['pdftocairo','-png','-r','600','-singlefile',str(FIG/'Figure_5_SLE_USD_20repeats.pdf'),str(FIG/'Figure_5_SLE_USD_20repeats')],check=True)
    audit=dict(page_size_bp=[800,1005],placements=page.records,panel_letters=LABELS,
        unchanged_panel_content=['A','B','C','E','F','G'],modified_main_panel='D',main_D_subplots=5,
        abundance_comparisons_moved_to_supplements=True)
    (FIG/'COMPOSITION_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    plot.LABELS=LABELS;plot.export_ppt()
    ppt=OUT/'pptx/Figure_5_SLE_multimetric_editable_panels.pptx'
    with ZipFile(ppt) as z:files={n:z.read(n) for n in z.namelist()}
    presentation=ET.fromstring(files['ppt/presentation.xml'])
    presentation.find(f'{{{plot.plot.package.P}}}sldSz').set('cy',str(plot.plot.ppt.emu(1005)))
    files['ppt/presentation.xml']=ET.tostring(presentation)
    target=ppt.with_name('Figure_5_SLE_USD_20repeats_editable_panels.pptx')
    with ZipFile(target,'w',ZIP_DEFLATED) as z:
        for name,value in files.items():z.writestr(name,value)
    ppt.unlink()
    audit=json.loads((OUT/'pptx/AUDIT.json').read_text());audit['page_size_bp']=[800,1005]
    (OUT/'pptx/AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')

def documentation():
    caption=(SOURCE/'Figure_5_caption.tex').read_text();start=caption.index(r'\textbf{(D)}');end=caption.index(r'\textbf{(E)}')
    caption=caption[:start]+r'''\textbf{(D)} Five RNA-related Full-reference comparisons at the same planned cost of USD 19,547.59 (mean and SD across 20 sampling repeats; points show individual repeats); arrows indicate the favorable direction, and IFN-effect errors use fixed Full-donor weights (STAR Methods).
'''+caption[end:]
    # Information includes the frozen local abundance-plus-RNA definition;
    # describe the focus as molecular and information endpoints, not RNA only.
    caption=caption.replace('Five RNA-related Full-reference comparisons','Five molecular and information comparisons with Full data')
    (OUT/'Figure_5_caption.tex').write_text(caption)
    supplementary=r'''\begin{figure}[p]
\centering\includegraphics[width=\linewidth]{../figures/Figure_S_abundance_effect_errors.pdf}
\caption{\textbf{Cell-abundance effect recovery at equal planned cost.}
Absolute deviations of covariate-adjusted SLE effects from Full data for
naive CD4 T cells, classical monocytes, and GZMH-positive cytotoxic T cells,
using fixed Full-donor precision weights; bars and error bars show means and
SDs across 20 repeats, and points show individual repeats. Errors are expressed
in percentage points and use a common vertical scale. All three designs and
all repeats are retained.}
\label{fig:sle-abundance-errors}\end{figure}
'''
    (OUT/'Supplementary_abundance_figure.tex').write_text(supplementary)
    methods=(SOURCE/'Methods_USD.tex').read_text().replace('The eight descriptive comparisons in Figure~\\ref{fig51}D',
        'The five main-panel comparisons in Figure~\\ref{fig51}D and the supplementary population-specific abundance comparisons')
    methods=methods.replace(r'The three population-specific abundance errors in Figure~\ref{fig51}D',
        r'The three population-specific abundance errors in Figure~\ref{fig:sle-abundance-errors}')
    methods+='\nThe main-panel focus was changed after examination of the population-specific results; complete abundance-effect comparisons remain available in the supplementary figure and source tables.\n'
    (OUT/'Methods_USD.tex').write_text(methods)
    results=(SOURCE/'Results_USD.tex').read_text().replace(
        'These results support an information-constrained resource allocation rather than universal superiority across biological metrics.',
        r'These results support an information-constrained resource allocation rather than universal superiority across biological metrics; More cells yielded smaller mean abundance-effect errors for all three prespecified populations (Figure~\ref{fig:sle-abundance-errors}).')
    (OUT/'Results_USD.tex').write_text(results)
    plan=json.loads((OUT/'DISPLAY_METRIC_PLAN.json').read_text())
    plan.update(main_displayed_metric_ids=[m for m,label,d in SPECS],main_display_count=5,
        supplementary_population_errors=[p[0] for p in POPS],
        presentation_changed_after_population_results_observed=True,
        complete_abundance_results_preserved_and_reported=True)
    (OUT/'DISPLAY_METRIC_PLAN.json').write_text(json.dumps(plan,indent=2)+'\n')
    intro='''# 主图D：分子和信息指标；丰度比较移至补充材料

主图D保留五个指标，压缩为一行；E/F/G整体向上移动，页面由800×1100缩短为800×1005。三种细胞的丰度效应误差保留于Figure_S_abundance_effect_errors及完整补充图包，并保留全部20次结果。

这是查看结果后的主图展示范围调整，没有重拟合、重抽样、改阈值或删除数据。More cells在三种丰度效应误差的平均值上均较小；正文保留这一结果，因此不声称RMT在所有生物指标上最好。主图的五项结果仍是同一计划预算下的回顾性比较。

'''
    (OUT/'README_CN.md').write_text(intro+'## 完整结果及原始八项展示定义\n\n'+(SOURCE/'README_CN.md').read_text())

def main():
    if OUT.exists():raise FileExistsError('Keep previous versions')
    shutil.copytree(SOURCE,OUT,ignore=shutil.ignore_patterns('*.zip','*.log','*.aux'))
    plot.OUT=OUT;plot.FIG=FIG;plot.plot.OUT=OUT;plot.plot.FIG=FIG;plot.plot.style()
    figures();compose();documentation()
    check=OUT/'manuscript_check'
    tex=(SOURCE/'manuscript_check/check.tex').read_text().replace(r'\begin{thebibliography}',
        r'\input{../Supplementary_abundance_figure.tex}\clearpage'+'\n'+r'\begin{thebibliography}')
    (check/'check.tex').write_text(tex)
    for _ in range(2):
        p=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','check.tex'],cwd=check,capture_output=True,text=True)
        assert p.returncode==0,p.stdout[-2000:]
    assert 'undefined' not in (check/'check.log').read_text().lower()
    for p in SOURCE.glob('*.csv'):assert sha(p)==sha(OUT/p.name)
    for name in ['A_workflow','B_retention_surfaces','C_minimum_cost','E_abundance_IFN','F_IFN_associations','G_recovery']:
        assert sha(FIG/f'Panel_{name}.pdf')==sha(SOURCE/'figures'/f'Panel_{name}.pdf')
    text=subprocess.check_output(['pdftotext',str(FIG/'Panel_D_RNA_comparisons.pdf'),'-'],text=True)
    assert 'Abundance' not in text and 'DE recovery' in text
    audit=json.loads((SOURCE/'PUBLICATION_AUDIT.json').read_text())
    audit.update(main_PDF_sha256=sha(FIG/'Figure_5_SLE_USD_20repeats.pdf'),n_main_metrics=5,n_main_displayed_endpoints=5,
        abundance_comparisons_reported_in_supplement=True,complete_abundance_data_retained=True,
        post_result_display_change_disclosed=True,page_size_bp=[800,1005],
        main_D_layout='one row, five plots',all_original_result_CSVs_byte_identical=True)
    (OUT/'PUBLICATION_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    shutil.copy2(__file__,OUT/Path(__file__).name)
    files=[p for p in OUT.rglob('*') if p.is_file() and p.suffix not in ['.zip','.log','.aux'] and p.name!='DELIVERY_SHA256.json']
    (OUT/'DELIVERY_SHA256.json').write_text(json.dumps({str(p.relative_to(OUT)):sha(p) for p in files},indent=2)+'\n')
    package=OUT/'SLE_USD_20repeats_focused_main_package.zip'
    with ZipFile(package,'w',ZIP_DEFLATED) as z:
        for p in files:z.write(p,str(p.relative_to(OUT)))
        z.write(OUT/'DELIVERY_SHA256.json','DELIVERY_SHA256.json')
    with ZipFile(package) as z:assert z.testzip() is None
    print('PASS main D focused; complete abundance outcomes retained in supplement and Results.',flush=True)

if __name__=='__main__':main()
