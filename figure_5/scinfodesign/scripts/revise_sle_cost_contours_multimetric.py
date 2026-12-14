#!/usr/bin/env python3
"""Recompose C/D from frozen analyses. No model fitting or new sampling."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib, json, shutil, subprocess
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image
import plot_sle_ten_repeat_validation as plot

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'scinfodesign/outputs'
SOURCE=BASE/'309_sle_current_designs_only'
PREVIOUS=BASE/'310_sle_panel_d_three_strategies'
OUT=BASE/'311_sle_cost_contours_multimetric'
FIG=OUT/'figures'
FULL='C_FULL_CELLS_FULL_RNA'
NAMES={'G0.75_L0.60':'RMT','depth_priority':'Deeper','cells_priority':'More cells'}
ORDER=['RMT','Deeper','More cells']
COLORS={'RMT':'#D9604C','Deeper':'#D39A39','More cells':'#7B6BA6'}
EP=['BIO1_NAIVE_CD4','BIO2_CLASSICAL_MONOCYTE','BIO3_GZMH_CD8','BIO4_CM_UP_PAN',
    'BIO5_CM_UP_MONOCYTE','BIO6_IFN_NAIVE_LINK_PAN','BIO7_IFN_NAIVE_LINK_MONOCYTE']
EP_LABEL=['Naive CD4 T','Classical mono.','GZMH+ cyto. T','Pan-IFN','Monocyte IFN','Pan-IFN','Monocyte IFN']
MODES=['global','local_T4_naive','local_CytoT_GZMHplus','local_cM']
MODE_LABEL=['Global','Naive CD4 T','GZMH+ cyto. T','Classical mono.']
SPECS=[('DE_recovery','DE recovery (%) ↑','higher'),
       ('DE_effect_error','DE effect NRMSE ↓','lower'),
       ('abundance_effect_error','Abundance error (pp) ↓','lower'),
       ('IFN_effect_error','IFN effect error ↓','lower'),
       ('IFN_association_error','IFN correlation error ↓','lower'),
       ('information_error','Information deviation (%) ↓','lower')]
LABELS=[(20,22,'A'),(20,163,'B'),(440,163,'C'),(20,357,'D'),(20,610,'E'),(465,610,'F'),(20,905,'G')]

def designs():
    d=pd.read_csv(SOURCE/'THRESHOLD_DESIGNS.csv')
    d=d[d.threshold_id.isin(NAMES)].copy();d['strategy']=d.threshold_id.map(NAMES)
    return d.set_index('strategy').loc[ORDER].reset_index()

def clean_axis(ax):
    for side in ['top','right']:ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8,length=3,pad=2)

def save(fig,name):
    plot.save(fig,name)

def prepare_metrics(d):
    """Only summaries of previously computed, fixed denominators/weights."""
    ids=d.dataset_id.tolist();mapping=d.set_index('dataset_id').strategy.to_dict()
    de=pd.read_csv(SOURCE/'DE_METRICS_ALL_TEN_REPEATS.csv')
    de=de[de.dataset_id.isin(ids)].copy()
    assert len(de)==30 and de.n_full_discoveries.eq(502).all()
    assert np.isfinite(de.logFC_NRMSE_strict).all()
    bio=pd.read_csv(BASE/'308_sle_ten_repeat_validation/BIOLOGICAL_SENTINEL_EFFECTS.csv')
    bio=bio[bio.dataset_id.isin(ids+[FULL]) & bio.weighting.eq('fixed_Full_donor_weights') &
        bio.stratum.isin(['meta_IVW','meta_FisherZ'])].copy()
    assert len(bio)==280 and not bio.duplicated(['dataset_id','repeat','endpoint_id']).any()
    full=bio[bio.dataset_id.eq(FULL)][['repeat','endpoint_id','estimate']].rename(columns={'estimate':'Full_estimate'})
    effects=bio[bio.dataset_id.isin(ids)].merge(full,on=['repeat','endpoint_id'],validate='many_to_one')
    effects['absolute_error']=abs(effects.estimate-effects.Full_estimate)
    effects['strategy']=effects.dataset_id.map(mapping)
    effects.to_csv(OUT/'ALL_CLINICAL_EFFECTS_AND_ERRORS.csv',index=False)
    inf=pd.read_csv(SOURCE/'INFORMATION_AND_FIXED_SCORE_METRICS.csv')
    inf=inf[inf.dataset_id.isin(ids)].copy();assert len(inf)==120
    inf['strategy']=inf.dataset_id.map(mapping)
    inf['absolute_relative_information_deviation']=abs(inf.observed_retention_vs_Full-1)
    inf.to_csv(OUT/'ALL_INFORMATION_AND_AUC_METRICS.csv',index=False)
    records=[]
    for row in de.itertuples():
        common=dict(dataset_id=row.dataset_id,strategy=mapping[row.dataset_id],repeat=row.repeat)
        vals={'DE_recovery':100*row.retention_fraction,'DE_effect_error':row.logFC_NRMSE_strict}
        e=effects[effects.dataset_id.eq(row.dataset_id)&effects['repeat'].eq(row.repeat)].set_index('endpoint_id')
        assert set(e.index)==set(EP)
        vals.update(abundance_effect_error=100*e.loc[EP[:3],'absolute_error'].mean(),
            IFN_effect_error=e.loc[EP[3:5],'absolute_error'].mean(),
            IFN_association_error=e.loc[EP[5:],'absolute_error'].mean(),
            information_error=100*inf.loc[inf.dataset_id.eq(row.dataset_id)&inf['repeat'].eq(row.repeat),
                'absolute_relative_information_deviation'].mean())
        for metric,value in vals.items():records.append(dict(**common,metric=metric,value=float(value)))
    raw=pd.DataFrame(records);assert len(raw)==180 and np.isfinite(raw.value).all()
    raw.to_csv(OUT/'MULTIMETRIC_PER_REPEAT.csv',index=False)
    summary=raw.groupby(['metric','strategy'],sort=False).value.agg(['mean','std','min','max','count']).reset_index()
    summary['direction']=summary.metric.map({x:z for x,y,z in SPECS})
    summary.to_csv(OUT/'MULTIMETRIC_MEAN_SD.csv',index=False)
    de['strategy']=de.dataset_id.map(mapping);de.to_csv(OUT/'ALL_DE_METRICS.csv',index=False)
    resources=pd.read_csv(SOURCE/'RESOURCE_ATTAINMENT_BY_DESIGN_REPEAT.csv')
    resources=resources[resources.dataset_id.isin(ids)].drop(columns='short').copy()
    resources['strategy']=resources.dataset_id.map(mapping)
    resources.to_csv(OUT/'RESOURCE_ATTAINMENT_TEN_REPEATS.csv',index=False)
    donors=pd.read_csv(SOURCE/'DONOR_RESOURCE_ATTAINMENT_TEN_REPEAT_SUMMARY.csv')
    donors=donors[donors.dataset_id.isin(ids)].drop(columns='short').copy()
    donors['strategy']=donors.dataset_id.map(mapping)
    donors.to_csv(OUT/'DONOR_RESOURCE_ATTAINMENT.csv',index=False)
    d.to_csv(OUT/'THREE_DESIGNS_AND_PREDICTED_RETENTION.csv',index=False)
    print(summary.to_string(index=False),flush=True)
    return raw,summary,effects,inf,resources,donors

def panel_c(d):
    f=pd.read_csv(BASE/'307_sle_monetary_cost_update/figures/PANEL_C_CURVE_SOURCE.csv')
    np.testing.assert_allclose(d.cost_EUR,d.cost_EUR.iloc[0],atol=1e-8)
    cost=d.cost_EUR.iloc[0];ss=np.linspace(40,1800,2000)
    # Frozen search cap differs slightly from the feasible integer Deeper point.
    bridge=json.loads((BASE/'307_sle_monetary_cost_update/PROTOCOL_LOCK.json').read_text())['central_bridge']
    upper=float(plot.oldplot.umi_to_reads(plot.oldplot.U_MAX,bridge['u_infinity'],bridge['k_half_reads_per_cell']))
    lower=float(plot.oldplot.umi_to_reads(250.,bridge['u_infinity'],bridge['k_half_reads_per_cell']))
    fig=plt.figure(figsize=(400/72,180/72));ax=fig.add_axes([59/400,31/180,325/400,135/180])
    minimum=np.maximum(f.global_requirement_R,f.local_requirement_R)
    ax.fill_between(f.S,minimum,upper,where=np.isfinite(minimum)&(minimum<=upper),color='#E5F2EC',lw=0)
    contour=[]
    for c in [8000.,12000.,20000.,24000.,28000.]:
        rr=c/(256*plot.B*ss)-plot.A/plot.B
        valid=(rr>=lower)&(rr<=upper)
        ax.plot(ss,np.where(valid,rr,np.nan),c='#C3C9CF',lw=.75,zorder=1)
        sx=c/(256*(plot.A+plot.B*10800))
        ax.text(sx,10800,f'€{c/1000:.0f}k',fontsize=6.5,c='#7F878E',rotation=-48,ha='center',va='center',
            bbox=dict(fc='white',ec='none',pad=.3,alpha=.8))
        contour.extend(dict(cost_EUR=c,S=float(s),R=float(r)) for s,r in zip(ss[valid],rr[valid]))
    ax.plot(f.S,f.global_requirement_R,c='#6C4AA0',lw=1.4,zorder=2)
    ax.plot(f.S,f.local_requirement_R,c='#ED9717',lw=1.6,zorder=2)
    rr=cost/(256*plot.B*ss)-plot.A/plot.B;valid=(rr>=lower)&(rr<=upper)
    ax.plot(ss,np.where(valid,rr,np.nan),c='#35A36D',lw=1.45,dashes=[4,2.5],zorder=3)
    contour.extend(dict(cost_EUR=float(cost),S=float(s),R=float(r)) for s,r in zip(ss[valid],rr[valid]))
    for row,marker,offset in zip(d.itertuples(),['*','^','s'],[(10,4),(10,-3),(-8,13)]):
        ax.scatter(row.S_cells_per_donor,row.R_read_pairs_per_cell,s=95 if marker=='*' else 30,
            marker=marker,c=COLORS[row.strategy],ec='white',lw=.6,zorder=5)
        ax.annotate(row.strategy,(row.S_cells_per_donor,row.R_read_pairs_per_cell),xytext=offset,
            textcoords='offset points',ha='right' if row.strategy=='More cells' else 'left',
            va='top' if row.strategy=='Deeper' else 'bottom',fontsize=8,color='#333')
    ax.text(1280,13700,'Predicted feasible region',color='#71857A',ha='center',fontsize=7.6)
    ax.text(1650,3850,'Local',color='#ED9717',fontsize=7.7)
    ax.text(300,2050,'Global',color='#6C4AA0',fontsize=7.7)
    ax.set_xlim(0,1800);ax.set_ylim(0,15400)
    ax.set_xticks([0,500,1000,1500]);ax.set_yticks([0,5000,10000,15000],['0','5,000','10,000','15,000'])
    ax.set_xlabel('Cells per donor',fontsize=9,labelpad=3)
    ax.set_ylabel('GEX read pairs per cell',fontsize=9,labelpad=3)
    fig.legend(handles=[Line2D([],[],c='#C3C9CF',lw=.8,label='Cost contours'),
        Line2D([],[],c='#35A36D',lw=1.4,ls='--',label='Minimum feasible cost')],
        loc='upper left',bbox_to_anchor=(.23,1.015),ncol=2,fontsize=6.5,frameon=False,handlelength=1.8,columnspacing=1)
    clean_axis(ax);save(fig,'Panel_C_minimum_cost')
    f.to_csv(FIG/'PANEL_C_FROZEN_INFORMATION_BOUNDARIES.csv',index=False)
    pd.DataFrame(contour).to_csv(FIG/'PANEL_C_COST_CONTOURS.csv',index=False)
    d.to_csv(FIG/'PANEL_C_THREE_POINTS.csv',index=False)

def panel_d(d,raw,summary):
    w,h=800,240;fig=plt.figure(figsize=(w/72,h/72))
    ax=fig.add_axes([71/w,46/h,147/w,139/h])
    y=np.arange(3)[::-1]
    prep=d.prep_cost_EUR.to_numpy()/1000;seq=d.sequencing_cost_EUR.to_numpy()/1000
    ax.barh(y,prep,height=.5,color='#7E6AAF',label='Preparation')
    ax.barh(y,seq,left=prep,height=.5,color='#E8A13B',label='Sequencing')
    for j,p,s in zip(y,prep,seq):
        ax.text(p/2,j,f'{p:.1f}',ha='center',va='center',c='white',fontsize=8)
        ax.text(p+s/2 if s>=1 else p+s+1,j,f'{s:.1f}',ha='center',va='center',fontsize=8)
    ax.set_yticks(y,ORDER);ax.set_xlim(0,19);ax.set_xticks([0,5,10,15])
    ax.set_xlabel('Reference cost (kEUR)',fontsize=8.5,labelpad=4)
    ax.tick_params(axis='y',length=0,pad=5,labelsize=8.5)
    ax.text(.49,1.20,'Same planned cost: €16,528',ha='center',transform=ax.transAxes,fontsize=8.5)
    ax.legend(loc='lower left',bbox_to_anchor=(-.03,1.01),ncol=2,fontsize=7,frameon=False,handlelength=1,columnspacing=.8)
    clean_axis(ax)
    positions=[(293,147),(466,147),(639,147),(293,43),(466,43),(639,43)]
    for (metric,label,direction),(x,bottom) in zip(SPECS,positions):
        a=fig.add_axes([x/w,bottom/h,137/w,67/h])
        for j,strategy in enumerate(ORDER):
            s=raw[raw.metric.eq(metric)&raw.strategy.eq(strategy)].sort_values('repeat')
            r=summary[summary.metric.eq(metric)&summary.strategy.eq(strategy)].iloc[0]
            a.bar(j,r['mean'],color=COLORS[strategy],width=.53,alpha=.78)
            a.scatter(j+np.linspace(-.13,.13,10),s.value,s=5,c='#333',alpha=.5,zorder=3,linewidths=0)
            a.errorbar(j,r['mean'],yerr=r['std'],fmt='none',c='#333',capsize=2,lw=.75,zorder=4)
        a.set_title(label,fontsize=8.4,pad=5,loc='center')
        a.set_xticks(range(3),['RMT','Deeper','More\ncells'])
        top=raw[raw.metric.eq(metric)].value.max()*1.15
        if metric=='DE_recovery':top=100;a.set_yticks([0,50,100])
        a.set_ylim(0,top);clean_axis(a);a.tick_params(axis='x',labelsize=7.2)
        if metric!='DE_recovery':a.yaxis.set_major_locator(plt.MaxNLocator(3))
    save(fig,'Panel_D_cost_and_multimetric')

def supplemental(effects,inf,donors):
    fig,axes=plt.subplots(3,3,figsize=(10,8));fig.subplots_adjust(left=.09,right=.97,bottom=.11,top=.94,wspace=.38,hspace=.65)
    for i,(ep,title) in enumerate(zip(EP,EP_LABEL)):
        ax=axes.flat[i];subset=effects[effects.endpoint_id.eq(ep)]
        factor=100 if i<3 else 1
        ref=subset.Full_estimate.iloc[0]*factor
        np.testing.assert_allclose(subset.Full_estimate,subset.Full_estimate.iloc[0],atol=1e-12)
        ax.axhline(ref,c='#555',ls='--',lw=1)
        for j,name in enumerate(ORDER):
            v=subset[subset.strategy.eq(name)].sort_values('repeat').estimate*factor
            ax.scatter(j+np.linspace(-.12,.12,10),v,color=COLORS[name],s=12,alpha=.7)
            ax.errorbar(j,v.mean(),yerr=v.std(),fmt='D',c='black',ms=3,capsize=2,lw=.8)
        ax.set_title(title,fontsize=10);ax.set_xticks(range(3),['RMT','Deeper','More cells'],fontsize=8)
        ax.set_ylabel('Abundance effect (pp)' if i<3 else 'IFN score effect' if i<5 else 'Combined Pearson r',fontsize=9)
        clean_axis(ax)
    for ax in list(axes.flat)[7:]:ax.set_visible(False)
    fig.legend(handles=[Line2D([],[],ls='--',c='#555',label='Full reference'),
        Line2D([],[],marker='D',c='black',ls='',label='Mean ± SD across 10 repeats')],loc='lower center',ncol=2,frameon=False,fontsize=9)
    save(fig,'Figure_S_all_clinical_effects')
    fig,axes=plt.subplots(2,4,figsize=(10,5.5));fig.subplots_adjust(left=.08,right=.98,bottom=.15,top=.92,wspace=.4,hspace=.45)
    for j,mode in enumerate(MODES):
        s=inf[inf['mode'].eq(mode)]
        for i,key in enumerate(['observed_retention_vs_Full','fixed_pilot_score_AUC']):
            ax=axes[i,j]
            ref=1 if i==0 else s.fixed_pilot_score_AUC_Full.iloc[0]
            ax.axhline(ref,c='#555',ls='--',lw=.9)
            for k,name in enumerate(ORDER):
                v=s[s.strategy.eq(name)].sort_values('repeat')[key]
                ax.scatter(k+np.linspace(-.12,.12,10),v,s=10,c=COLORS[name],alpha=.6)
                ax.errorbar(k,v.mean(),yerr=v.std(),fmt='D',c='black',ms=3,capsize=2,lw=.8)
            if i==0:ax.set_title(MODE_LABEL[j],fontsize=10)
            ax.set_xticks(range(3),['RMT','Deeper','More\ncells'],fontsize=8)
            if j==0:ax.set_ylabel('Observed information / Full' if i==0 else 'Fixed-pilot disease-score AUC',fontsize=9)
            clean_axis(ax)
    fig.text(.5,.025,'Dashed lines: Full reference; information ratios above one are retained without clipping.',ha='center',fontsize=9)
    save(fig,'Figure_S_all_information_and_AUC')
    fig,axes=plt.subplots(2,2,figsize=(8.5,6.5));fig.subplots_adjust(left=.10,right=.98,bottom=.12,top=.94,hspace=.37,wspace=.24)
    for ax,(disease,anc) in zip(axes.flat,[('Healthy','Asian'),('Healthy','European American'),('SLE','Asian'),('SLE','European American')]):
        s=donors[donors.disease_label.eq(disease)&donors.ancestry.eq(anc)]
        for j,name in enumerate(ORDER):
            v=s[s.strategy.eq(name)].sort_values('donor_id')
            jitter=np.array([(plot.stable_hash(str(x)+'|ATTAINMENT_PLOT')%10001/10000-.5)*.44 for x in v.donor_id])
            ax.scatter(j+jitter,v.attainment_percent,s=10,color=COLORS[name],alpha=.6)
            ax.plot([j-.23,j+.23],[v.attainment_percent.median()]*2,c='black',lw=1)
        ax.axhline(100,c='#777',ls='--',lw=.8);ax.set_ylim(0,106)
        ax.set_title(f'{disease} · {anc} (n = {s.donor_id.nunique()})',fontsize=10)
        ax.set_xticks(range(3),ORDER);ax.set_ylabel('Achieved / target mean UMI (%)',fontsize=9);clean_axis(ax)
    fig.text(.5,.025,'Each point: one donor averaged across 10 repeats; black lines: medians.',ha='center',fontsize=9)
    save(fig,'Figure_S_three_strategy_resource_attainment')

def compose():
    # Keep every other panel byte-for-byte, including the user's source raster.
    for n in ['Panel_A_workflow.pdf','Panel_B_retention_surfaces.pdf','Panel_E_abundance_IFN.pdf',
              'Panel_F_IFN_associations.pdf','Panel_G_recovery.pdf','Panel_A_original_source.png']:
        shutil.copy2(PREVIOUS/'figures'/n,FIG/n)
    plot.layout.OUT=FIG;page=plot.layout.Page(800,1100)
    for name,x,y,w,size in [
        ('Panel_A_workflow',75,12,650,(650,650*1514/7556)),
        ('Panel_B_retention_surfaces',15,150,350,(370,180)),
        ('Panel_C_minimum_cost',380,150,405,(400,180)),
        ('Panel_D_cost_and_multimetric',0,345,800,(800,240)),
        ('Panel_E_abundance_IFN',0,595,440,(440,280)),
        ('Panel_F_IFN_associations',445,595,350,(350,280)),
        ('Panel_G_recovery',0,890,800,(800,200))]:
        page.place(FIG/f'{name}.pdf',x,y,w,size)
    for x,y,label in LABELS:page.letter(x,y,label)
    page.tex=[x.replace(r'\fontsize{11}{13}',r'\fontsize{16}{18}') for x in page.tex]
    page.save('Figure_5_SLE_multimetric')
    shutil.copy2(FIG/'Figure_5_SLE_multimetric.png',FIG/'Figure_5_SLE_multimetric_preview.png')
    subprocess.run(['pdftocairo','-png','-r','600','-singlefile',str(FIG/'Figure_5_SLE_multimetric.pdf'),str(FIG/'Figure_5_SLE_multimetric')],check=True)
    audit=dict(page_size_bp=[800,1100],placements=page.records,panel_letters=LABELS,
        unchanged_panels=['A','B','E','F','G'],modified_panels=['C','D'])
    (FIG/'COMPOSITION_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')

def export_ppt():
    audit=json.loads((FIG/'COMPOSITION_AUDIT.json').read_text());dest=OUT/'pptx';dest.mkdir(exist_ok=True)
    media=[];records=[];ppt=plot.ppt;package=plot.package
    for i,r in enumerate(audit['placements']):
        image=dest/f'Panel_{"ABCDEFG"[i]}.png'
        subprocess.run(['pdftocairo','-png','-r','600','-singlefile',r['source'],str(image.with_suffix(''))],check=True)
        media.append(image.read_bytes())
        with Image.open(image) as im:size=im.size
        records.append(dict(panel='ABCDEFG'[i],pixel_size=size,placement=r))
    with ZipFile(ppt.TEMPLATE) as z:files={n:z.read(n) for n in z.namelist() if not n.startswith('ppt/media/')}
    tree=ET.fromstring(files['ppt/slides/slide1.xml'])
    group=''.join(ET.tostring(child,encoding='unicode') for child in list(tree.find(f'{{{package.P}}}cSld/{{{package.P}}}spTree'))[:2])
    shapes=''.join(ppt.picture(i,'ABCDEFG'[i],r) for i,r in enumerate(audit['placements']))
    shapes+=''.join(ppt.textbox(i+1,x,y,l) for i,(x,y,l) in enumerate(LABELS))
    ns=f'xmlns:p="{package.P}" xmlns:a="{package.A}" xmlns:r="{package.R}"'
    files['ppt/slides/slide1.xml']=f'<p:sld {ns}><p:cSld><p:spTree>{group}{shapes}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'.encode()
    files['ppt/slides/_rels/slide1.xml.rels']=package.rels([('rId1','slideLayout','../slideLayouts/slideLayout1.xml')]+[(f'rId{i+2}','image',f'../media/panel_{i+1}.png') for i in range(7)]).encode()
    presentation=ET.fromstring(files['ppt/presentation.xml']);presentation.set('autoCompressPictures','0')
    size=presentation.find(f'{{{package.P}}}sldSz');size.set('cx',str(ppt.emu(800)));size.set('cy',str(ppt.emu(1100)))
    files['ppt/presentation.xml']=ET.tostring(presentation)
    target=dest/'Figure_5_SLE_multimetric_editable_panels.pptx'
    with ZipFile(target,'w',ZIP_DEFLATED) as z:
        for n,b in files.items():z.writestr(n,b)
        for i,b in enumerate(media):z.writestr(f'ppt/media/panel_{i+1}.png',b)
    with ZipFile(target) as z:
        assert z.testzip() is None
        tree=ET.fromstring(z.read('ppt/slides/slide1.xml'))
        assert len(tree.findall(f'.//{{{package.P}}}pic'))==7 and len(tree.findall(f'.//{{{package.P}}}sp'))==7
        ids=[x.get('id') for x in tree.findall(f'.//{{{package.P}}}cNvPr')];assert len(ids)==len(set(ids))
    (dest/'AUDIT.json').write_text(json.dumps(dict(status='PASS',page_size_bp=[800,1100],independent_images=7,editable_labels=7,render_dpi=600,panels=records),indent=2)+'\n')

def documentation(summary):
    caption=(PREVIOUS/'Figure_5_caption.tex').read_text()
    start=caption.index(r'\textbf{(C)}');end=caption.index(r'\textbf{(E)}')
    caption=caption[:start]+r'''\textbf{(C)} RMT, Deeper, and More cells allocations on the same planned-cost contour (green dashed); gray contours show other costs, solid curves show information requirements, and shading marks predicted feasibility. The star marks the minimum-cost feasible design.
\textbf{(D)} Preparation and sequencing cost allocation and six comparisons with Full data (mean and SD across 10 repeats; points show repeats); arrows indicate the favorable direction. Errors summarize DE effects, three abundance effects, two IFN effects, and two IFN--abundance correlations. Information deviation is the mean absolute percentage deviation of four observed information ratios from one. Clinical effect errors use fixed Full-donor precision weights (STAR Methods).
'''+caption[end:]
    (OUT/'Figure_5_caption.tex').write_text(caption)
    table=summary.pivot(index='metric',columns='strategy',values='mean').loc[[x[0] for x in SPECS],ORDER]
    markdown='| Metric | RMT | Deeper | More cells |\n| --- | ---: | ---: | ---: |\n'
    markdown+='\n'.join('| '+str(idx)+' | '+' | '.join(f'{v:.6f}' for v in row)+' |' for idx,row in table.iterrows())
    lines=['# Figure update: C and D','',
        'Frozen information model, price coefficients, allocations, cohort, QC and sampling seeds are unchanged. Only existing results are summarized and plotted. No historical allocation or Middle is shown in this version.','',
        '## C: cost and feasibility',
        'All three allocations have the same planned reference cost, €16,527.93647. Gray contours use €8k, €12k, €20k, €24k and €28k. The green contour is the lowest-cost contour touching the frozen predicted feasible region. Its star is RMT (871 cells/donor, 8,022.8216 pairs/cell). Deeper and More cells lie on the same green contour but do not meet all predicted information requirements. The global and joint-local boundaries are copied directly from the prior frozen curve source. This is a minimum under the existing integer-cell search and calibrated depth bounds, not a proof of a physical universal optimum.','',
        '## D: what the cost plot means',
        'Three equal-length stacked bars mean the total planned cost is equal. Purple is allocated cell preparation/library expense; gold is sequencing expense. RMT: €10,405.55 + €6,122.39. Deeper: €7,992.32 + €8,535.62. More cells: €15,996.59 + €531.35. Values printed in the plot are kEUR. This is allocated reference cost, not an actual reaction purchase or achieved FASTQ cost.','',
        '## Metric definitions',
        'DE recovery uses the unchanged fixed 502 association denominator and same-sign FDR/effect-size criteria. DE NRMSE is the existing strict fixed-502 effect error. Abundance, IFN and correlation errors are mean absolute deviations from the paired Full reference, averaging 3, 2 and 2 endpoints, respectively. Abundance units are percentage points. All endpoints and all three strategies are retained. Information deviation is 100 × mean(|I_design/I_Full − 1|) across the four observed information modes, calculated within each repeat. Ratios above one are not clipped or interpreted as additional true information. This Full-referenced descriptive metric is distinct from the ceiling-normalized predicted constraints.','',
        'Clinical error summaries use the pre-existing fixed-Full-weight evaluation so the precision weighting definition is common between strategies. Existing E/F panels remain unchanged first-repeat, arm-weighted clinical views. No clinical model is rerun or retuned for this display. The supplementary clinical plot and CSV identify the fixed weighting explicitly.','',
        'All six main metric families were specified for this expanded display before computing its summaries; underlying outcomes were already observed. This is not preregistration. There is no weighted composite or outcome-based metric selection. All four fixed-pilot AUCs are also reported, including modes where Deeper performs better.','',
        '## Limitations',
        'Ten repeats quantify conditional downsampling variability in this same 256-donor cohort, not independent-cohort uncertainty. Cost is equal by plan; achieved resources are unequal because source data cap molecule depth. Deeper has more source-depth shortfalls. The resource supplement is retained. Comparisons support retrospective allocation tradeoffs under the frozen model and these caps, not universal superiority on every biological endpoint.','',
        '## Mean metrics (SD and repeat-level values in companion CSVs)','',markdown,'']
    (OUT/'README.md').write_text('\n'.join(lines))

def independent_checks(d,raw):
    source=pd.read_csv(SOURCE/'DE_ASSOCIATIONS_ALL_TEN_REPEATS.csv')
    source=source[source.dataset_id.isin(d.dataset_id)]
    assert len(source)==3*10*502 and source.estimable.all()
    for (dataset,repeat),g in source.groupby(['dataset_id','repeat']):
        expected=(g.FDR.lt(.05)&g.logFC.abs().gt(.5)&(np.sign(g.logFC)==np.sign(g.full_logFC)))
        np.testing.assert_array_equal(expected,g.retained)
        actual=raw[raw.dataset_id.eq(dataset)&raw['repeat'].eq(repeat)].set_index('metric').value
        np.testing.assert_allclose(actual.DE_recovery,100*expected.mean(),atol=1e-10)
        nrmse=np.sqrt(np.sum((g.logFC-g.full_logFC)**2)/np.sum(g.full_logFC**2))
        np.testing.assert_allclose(actual.DE_effect_error,nrmse,atol=1e-12)
    np.testing.assert_allclose(256*d.S_cells_per_donor*(plot.A+plot.B*d.R_read_pairs_per_cell),d.cost_EUR,atol=1e-8)
    predicted=d[['predicted_RI_global','predicted_RI_local_T4_naive',
        'predicted_RI_local_CytoT_GZMHplus','predicted_RI_local_cM']].to_numpy()
    assert np.array_equal((predicted+1e-12 >= [.75,.6,.6,.6]).all(axis=1),[True,False,False])
    frozen=json.loads((BASE/'306_sle_cost_update_protocol/FROZEN_INFORMATION_MODEL_AUDIT.json').read_text())
    for entry in frozen['source_files'].values():
        assert hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest()==entry['sha256']
    return dict(independently_recomputed_DE_associations=len(source),n_repeat_DE_checks=30,
        joint_cost_formula_verified=True,only_RMT_meets_all_predicted_requirements=True,
        frozen_original_information_sources_verified=True)

def main():
    OUT.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
    plot.OUT=OUT;plot.FIG=FIG;plot.style()
    d=designs();raw,summary,effects,inf,resources,donors=prepare_metrics(d)
    checks=independent_checks(d,raw)
    panel_c(d);panel_d(d,raw,summary);supplemental(effects,inf,donors)
    subprocess.run(['pdfunite',str(FIG/'Figure_S_all_clinical_effects.pdf'),
        str(FIG/'Figure_S_all_information_and_AUC.pdf'),str(FIG/'Figure_S_three_strategy_resource_attainment.pdf'),
        str(FIG/'Figure_S_SLE_all_endpoints.pdf')],check=True)
    compose();export_ppt();documentation(summary)
    for name in ['A_workflow','B_retention_surfaces','E_abundance_IFN','F_IFN_associations','G_recovery']:
        assert (FIG/f'Panel_{name}.pdf').read_bytes()==(PREVIOUS/'figures'/f'Panel_{name}.pdf').read_bytes()
    text=subprocess.check_output(['pdftotext',str(FIG/'Figure_5_SLE_multimetric.pdf'),'-'],text=True)
    assert 'Middle' not in text and all(n in text for n in ['RMT','Deeper','More cells'])
    hashes={str(p.relative_to(BASE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [
        SOURCE/'THRESHOLD_DESIGNS.csv',SOURCE/'DE_METRICS_ALL_TEN_REPEATS.csv',
        SOURCE/'INFORMATION_AND_FIXED_SCORE_METRICS.csv',BASE/'308_sle_ten_repeat_validation/BIOLOGICAL_SENTINEL_EFFECTS.csv']}
    (OUT/'AUDIT.json').write_text(json.dumps(dict(status='PASS',model_fit_prices_and_sampling_changed=False,
        n_strategies=3,n_repeats=10,n_main_metrics=6,n_repeat_metric_values=len(raw),
        common_planned_cost_EUR=float(d.cost_EUR.iloc[0]),source_hashes=hashes,
        unchanged_panels=['A','B','E','F','G'],PPT_editable_labels=7,independent_checks=checks),indent=2)+'\n')
    shutil.copy2(__file__,OUT/Path(__file__).name)
    print('PASS: C/D update, frozen analysis, all six metric families.',flush=True)

if __name__=='__main__':main()
