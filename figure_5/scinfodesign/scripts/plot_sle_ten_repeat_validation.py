#!/usr/bin/env python3
"""Resource diagnostics and seven-panel cost-visible SLE figure; no refitting."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import argparse,json,shutil,subprocess,hashlib
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image
import plot_sle_monetary_final as oldplot
import export_sle_editable_panels_pptx as ppt
import export_identical_sle_pptx as package
import split_sle_k562_main_figures as layout
from extend_sle_ten_repeats import OUT,OLD,ROOT,FULL,PRIMARY
from run_sle_monetary_update import A,B
from run_sle_step9_one_time_validation import stable_hash

FIG=OUT/'figures'
PA=ROOT/'PA.png'
PB=ROOT/'scinfodesign/outputs/301_sle_information_retention_label/SLE_B_surfaces.pdf'
COLORS={'RMT':'#D9604C','Old reads':'#7D92A5','Depth':'#D39A39','Middle':'#6E9C8C','Cells':'#7B6BA6'}
CURRENT_ONLY=False
DESIGN_ORDER=['RMT','Old reads','Depth','Middle','Cells']
LABELS=[(20,22,'A'),(20,163,'B'),(440,163,'C'),(20,357,'D'),(20,540,'E'),(465,540,'F'),(20,835,'G')]

def designs(results=False):
    f=pd.read_csv(OUT/('MAIN_DESIGN_RESULTS_TEN_REPEATS.csv' if results else 'THRESHOLD_DESIGNS.csv'))
    f['short']=f.threshold_id.map({'G0.75_L0.60':'RMT','old_reads_optimum':'Old reads','depth_priority':'Depth',
        'balanced_log_midpoint':'Middle','cells_priority':'Cells'})
    assert f.short.notna().all()
    return f

def style():
    oldplot.style();plt.rcParams.update({'font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8})

def save(fig,name):
    for ext in ['pdf','png','svg']:fig.savefig(FIG/f'{name}.{ext}',dpi=400,facecolor='white')
    plt.close(fig)

def resources():
    f=pd.read_csv(OUT/'DATASET_REALIZATION_BY_DONOR.csv',dtype={'donor_id':str})
    d=designs();target=pd.read_csv(OUT/'TARGET_DONORS.csv',dtype={'donor_id':str})
    assert f['repeat'].nunique()==10
    f=f.merge(target[['donor_id','disease','ancestry','dominant_processing_cohort']],on='donor_id',validate='many_to_one').merge(
        d[['dataset_id','short','S_cells_per_donor','U_UMI_per_cell','R_read_pairs_per_cell']],on='dataset_id',validate='many_to_one')
    f['achieved_to_target_percent']=100*f.achieved_mean_UMI/f.target_U
    f['expected_to_target_percent']=100*np.minimum(f.full_mean_UMI_selected_cells,f.target_U)/f.target_U
    f['disease_label']=np.where(f.disease.eq('systemic lupus erythematosus'),'SLE','Healthy')
    f.to_csv(OUT/'DONOR_RESOURCE_ATTAINMENT_ALL_REPEATS.csv',index=False)
    per_donor=f.groupby(['dataset_id','short','donor_id','disease_label','ancestry']).agg(
        actual_mean_UMI=('achieved_mean_UMI','mean'),target_mean_UMI=('target_U','first'),
        attainment_percent=('achieved_to_target_percent','mean'),attainment_min=('achieved_to_target_percent','min'),
        attainment_max=('achieved_to_target_percent','max'),under_depth_fraction=('under_depth','mean'),
        cells=('cells','first')).reset_index()
    per_donor.to_csv(OUT/'DONOR_RESOURCE_ATTAINMENT_TEN_REPEAT_SUMMARY.csv',index=False)
    by_stratum=f.groupby(['dataset_id','short','repeat','disease_label','ancestry']).agg(n_donors=('donor_id','size'),
        under_depth_donors=('under_depth','sum'),under_cells=('under_cell_capacity','sum'),
        achieved_UMI_mean=('achieved_mean_UMI','mean'),target_UMI=('target_U','first')).reset_index()
    by_stratum.to_csv(OUT/'RESOURCE_SHORTFALL_BY_DISEASE_ANCESTRY.csv',index=False)
    f.groupby(['dataset_id','short','repeat','dominant_processing_cohort','disease_label']).agg(
        n_donors=('donor_id','size'),under_depth_donors=('under_depth','sum'),
        mean_attainment_percent=('achieved_to_target_percent','mean')).reset_index().to_csv(
        OUT/'RESOURCE_SHORTFALL_BY_DOMINANT_COHORT.csv',index=False)
    summary=f.groupby(['dataset_id','short','repeat']).agg(donors=('donor_id','nunique'),actual_cells=('cells','sum'),
        under_depth_donors=('under_depth','sum'),under_cell_donors=('under_cell_capacity','sum')).reset_index()
    pooled=pd.read_csv(OUT/'POOLED_CELL_UMI_METRICS.csv')
    summary=summary.merge(pooled,on=['dataset_id','repeat'],validate='one_to_one')
    summary['actual_UMI_total_to_planned_target_fraction']=summary.total_UMI/(summary.dataset_id.map(d.set_index('dataset_id').U_UMI_per_cell)*
        256*summary.dataset_id.map(d.set_index('dataset_id').S_cells_per_donor))
    summary.to_csv(OUT/'RESOURCE_ATTAINMENT_BY_DESIGN_REPEAT.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(9.5,7.1),sharex=True,sharey=True)
    fig.subplots_adjust(left=.10,right=.98,bottom=.19,top=.94,hspace=.29,wspace=.17)
    order=[name for name in DESIGN_ORDER if name in set(d.short)]
    for i,(ax,(disease,ancestry)) in enumerate(zip(axes.flat,[('Healthy','Asian'),('Healthy','European American'),('SLE','Asian'),('SLE','European American')])):
        frame=per_donor[per_donor.disease_label.eq(disease)&per_donor.ancestry.eq(ancestry)]
        n=frame.donor_id.nunique();ax.set_title(f'{disease} · {ancestry} (n = {n})',fontsize=10)
        for j,name in enumerate(order):
            s=frame[frame.short.eq(name)]
            jitter=np.array([(stable_hash(str(v)+'|ATTAINMENT_PLOT')%10001/10000-.5)*.44 for v in s.donor_id])
            ax.scatter(j+jitter,s.attainment_percent,s=13,color=COLORS[name],alpha=.65,edgecolors='none')
            ax.plot([j-.23,j+.23],[s.attainment_percent.median()]*2,color='black',lw=1.2)
        ax.axhline(100,ls='--',c='#777',lw=.9)
        ax.set_xticks(range(len(order)),order);ax.tick_params(axis='x',labelbottom=True)
        ax.set_ylim(0,106);ax.set_yticks([0,25,50,75,100])
        if i%2==0:ax.set_ylabel('Achieved / target mean UMI (%)')
        ax.text(-.14,1.06,chr(65+i),transform=ax.transAxes,fontweight='bold',fontsize=14)
        for s in ['top','right']:ax.spines[s].set_visible(False)
    text='Targets (UMI/cell): '+ '; '.join(f'{r.short} {r.U_UMI_per_cell:,.0f}' for r in d.itertuples())
    fig.text(.54,.075,text,ha='center',fontsize=8)
    fig.text(.54,.035,'One point per donor: mean across 10 repeats; black bars: medians; dashed line: target',ha='center',fontsize=8)
    save(fig,'Figure_S_resource_attainment')
    # Absolute UMI units, same four strata. Shows the planned target and the
    # actually observed molecular means without inventing achieved raw reads.
    fig,axes=plt.subplots(2,2,figsize=(9.5,7.1),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.98,bottom=.13,top=.94,hspace=.28,wspace=.16)
    for i,(ax,(disease,ancestry)) in enumerate(zip(axes.flat,[('Healthy','Asian'),('Healthy','European American'),('SLE','Asian'),('SLE','European American')])):
        frame=per_donor[per_donor.disease_label.eq(disease)&per_donor.ancestry.eq(ancestry)]
        for name in order:
            s=frame[frame.short.eq(name)]
            ax.scatter(s.target_mean_UMI,s.actual_mean_UMI,s=13,alpha=.6,color=COLORS[name],edgecolors='none')
        ax.plot([0,2800],[0,2800],ls='--',color='#777',lw=.9)
        ax.set_xlim(0,2800);ax.set_ylim(0,2800);ax.set_title(f'{disease} · {ancestry}',fontsize=10)
        if i>=2:ax.set_xlabel('Planned mean UMI per cell')
        if i%2==0:ax.set_ylabel('Achieved mean UMI per cell')
        for s in ['top','right']:ax.spines[s].set_visible(False)
    fig.legend(handles=[Line2D([],[],marker='o',ls='',color=COLORS[s],label=s) for s in order],ncol=len(order),
        loc='lower center',frameon=False,fontsize=8)
    save(fig,'Figure_S_target_vs_observed_UMI')

def comparison_panel():
    d=designs(True).set_index('short').loc[['Old reads','RMT','Depth','Middle','Cells']].reset_index()
    metrics=pd.read_csv(OUT/'DE_METRICS_ALL_TEN_REPEATS.csv')
    fig=plt.figure(figsize=(800/72,170/72))
    axes=[fig.add_axes([62/800,34/170,300/800,120/170]),fig.add_axes([455/800,34/170,320/800,120/170])]
    x=np.arange(len(d));prep=256*d.S_cells_per_donor*A/1000;seq=d.planned_read_pairs*B/1000
    axes[0].bar(x,prep,color='#7E6AAF',label='Preparation',width=.6)
    axes[0].bar(x,seq,bottom=prep,color='#E8A13B',label='Sequencing',width=.6)
    axes[0].set_ylabel('Modeled cost (kEUR)',fontsize=10);axes[0].set_ylim(0,27)
    axes[0].set_yticks([0,10,20]);axes[0].legend(ncol=2,fontsize=9,loc='upper right',frameon=False,handlelength=1)
    saving=100*(1-d.loc[d.short.eq('RMT'),'cost_EUR'].iloc[0]/d.loc[d.short.eq('Old reads'),'cost_EUR'].iloc[0])
    axes[0].text(.015,.98,f'RMT vs old: −{saving:.1f}%',transform=axes[0].transAxes,
        va='top',fontsize=9,color='#444')
    axes[0].plot([.7,.7,4.3,4.3],[18,19.4,19.4,18],color='#555',lw=.7)
    axes[0].text(2.5,20.1,'Same planned cost',ha='center',fontsize=9)
    axes[1].bar(x,d.recovery_mean*100,yerr=d.recovery_SD*100,capsize=3,width=.6,
        color=[COLORS[n] for n in d.short],alpha=.8)
    for j,r in enumerate(d.itertuples()):
        f=metrics[metrics.dataset_id.eq(r.dataset_id)].sort_values('repeat')
        axes[1].scatter(j+np.linspace(-.14,.14,10),100*f.retention_fraction,s=9,c='#333',alpha=.65,zorder=3)
        axes[1].text(j,100*(r.recovery_mean+r.recovery_SD)+3,f'{100*r.recovery_mean:.1f}',
            ha='center',fontsize=9)
    axes[1].set_ylim(0,100);axes[1].set_yticks([0,50,100]);axes[1].set_ylabel('DE associations recovered (%)',fontsize=10)
    for ax in axes:
        ax.set_xticks(x,d.short);ax.tick_params(labelsize=10,length=3)
        for s in ['top','right']:ax.spines[s].set_visible(False)
    save(fig,'Panel_D_cost_and_recovery')
    d.to_csv(FIG/'PANEL_D_COMPARISON_SOURCE.csv',index=False)

def clinical_panels():
    # Reuse exact, prespecified repeat-0 source. No donor-wise pooling or new P.
    oldplot.teacher.EVALUATION=OLD/'figure_evaluation'
    fig,axes,_=oldplot.teacher.native_axes('D',440,280,[0,1,2,3])
    table=pd.read_csv(OLD/'figure_evaluation/BIOLOGICAL_SENTINEL_EFFECTS.csv')
    primary_id=designs().loc[lambda x:x.short.eq('RMT'),'dataset_id'].iloc[0]
    for source_name,destination in [('DONOR_BIOLOGY_SUMMARIES.csv','CLINICAL_DONOR_DATA_PLOTTED.csv'),
            ('BIOLOGICAL_SENTINEL_EFFECTS.csv','CLINICAL_ESTIMATES_PLOTTED.csv')]:
        source=pd.read_csv(OLD/'figure_evaluation'/source_name,dtype={'donor_id':str})
        source['display_dataset_id']=source.dataset_id
        source['dataset_id']=source.dataset_id.replace({PRIMARY:primary_id})
        source.to_csv(FIG/destination,index=False)
    pvals=table[table.stratum.eq('meta_IVW')].set_index(['dataset_id','endpoint_id'])
    records=[]
    for i,(ax,(x,y,w,h)) in enumerate(zip(axes,[(46,160,174,78),(250,160,174,78),(46,40,174,80),(250,40,174,80)])):
        ax.set_position([x/440,y/280,w/440,h/280]);ax.tick_params(labelsize=10,colors='#333')
        for t in list(ax.texts):t.remove()
        if i<2:
            ax.set_xticks([0,1,2],['Naive\nCD4 T','Classical\nmono.','GZMH+\ncyto. T']);ax.set_yticks([0,20,40,60])
            ax.set_ylabel('Cell abundance (%)' if i==0 else '',fontsize=10,labelpad=3)
            eps=['BIO1_NAIVE_CD4','BIO2_CLASSICAL_MONOCYTE','BIO3_GZMH_CD8']
        else:
            ax.set_xticks([0,1],['Pan-IFN','Monocyte\nIFN']);ax.set_ylabel('IFN module score' if i==2 else '',fontsize=10,labelpad=3)
            eps=['BIO4_CM_UP_PAN','BIO5_CM_UP_MONOCYTE']
        ds=FULL if i%2==0 else PRIMARY
        for j,ep in enumerate(eps):
            p=float(pvals.loc[(ds,ep),'p'])
            ax.text(j,1.23 if i<2 else 1.12,oldplot.teacher.p_label(p),transform=ax.get_xaxis_transform(),
                ha='center',va='top',fontsize=7.2,clip_on=False)
            records.append(dict(panel='E',dataset_id=primary_id if ds==PRIMARY else FULL,
                display_dataset_id=ds,endpoint_id=ep,p=p))
    for x,label in [(133,'Full data'),(337,'Selected design')]:fig.text(x/440,268/280,label,fontsize=11,fontweight='bold',ha='center')
    axes[1].legend(handles=[Patch(facecolor='#4C78A8',alpha=.7,label='Healthy'),Patch(facecolor=oldplot.biology.SELECTED,alpha=.7,label='SLE')],
        loc='upper right',fontsize=8,ncol=2,frameon=False,handlelength=1,columnspacing=.7,handletextpad=.3,borderpad=.1)
    save(fig,'Panel_E_abundance_IFN');pd.DataFrame(records).to_csv(FIG/'P_VALUES_PLOTTED.csv',index=False)
    fig,axes,_=oldplot.teacher.native_axes('E',350,280,[4,6,5,7])
    for i,(ax,(x,y,w,h)) in enumerate(zip(axes,[(40,160,128,83),(212,160,128,83),(40,50,128,75),(212,50,128,75)])):
        ax.set_position([x/350,y/280,w/350,h/280]);ax.tick_params(labelsize=10,colors='#333')
        ax.tick_params(axis='y',labelleft=i%2==0)
        ax.set_xticks([-1,0,1]);ax.set_yticks([0,10,20,30],['0','10','20','30'] if i%2==0 else ['','','',''])
        ax.set_xlabel('Pan-IFN score' if i<2 else 'Monocyte IFN score',fontsize=10)
        ax.set_ylabel('Naive CD4 T (%)' if i%2==0 else '',fontsize=10)
        for t in ax.texts:t.set_fontsize(9)
    for ax in axes[:2]:ax.set_title('')
    for x,label in [(104,'Full data'),(276,'Selected design')]:fig.text(x/350,268/280,label,fontsize=11,fontweight='bold',ha='center')
    fig.legend(handles=[Line2D([],[],marker='o',ls='',color='#E39A26',label='Asian'),Line2D([],[],marker='o',ls='',color='#4C78A8',label='European American')],
        loc='lower center',ncol=2,fontsize=7.5,frameon=False,bbox_to_anchor=(.55,.005))
    save(fig,'Panel_F_IFN_associations')

def workflow_panel():
    # Native layout overlay corrects a panel cross-reference after adding D.
    # The user's original raster is embedded without changing its bytes/aspect.
    height=650*1514/7556
    shutil.copy2(PA,FIG/'Panel_A_original_source.png')
    layout.OUT=FIG;page=layout.Page(650,height)
    page.place(PA,0,0,650,(7556,1514))
    page.tex.append(r'\put(550,'+f'{height-97}'+r'){\color[RGB]{217,232,229}\rule{85bp}{28bp}}')
    page.tex.append(r'\put(593,'+f'{height-84}'+r'){\makebox(0,0)[b]{\sffamily\bfseries\color[RGB]{47,132,197}\fontsize{10}{11}\selectfont (Panels E--G)}}')
    page.save('Panel_A_workflow')
    (FIG/'WORKFLOW_REFERENCE_UPDATE.json').write_text(json.dumps(dict(
        original_raster=str(PA),original_sha256=hashlib.sha256(PA.read_bytes()).hexdigest(),
        raster_file_modified=False,layout_overlay_only=True,
        old_reference='Panel D-F',new_reference='Panels E-G'),indent=2)+'\n')

def example_panel():
    source=pd.read_csv(OLD/'de/FIGURE_DISPLAY_SOURCE_ALL_REPEATS.csv')
    rows=pd.read_csv(OLD/'de/DISPLAY_ROWS_LOCK.csv').sort_values('display_row')
    rows=rows[~rows.module.eq('Unassigned')].reset_index(drop=True)
    mapping=oldplot.columns(pd.read_csv(OLD/'THRESHOLD_DESIGNS.csv'))
    # Give the three numeric labels within each group real whitespace.
    mapping['x']=[0.]+[1.25+2.75*g+.85*j for g in range(3) for j in range(3)]
    fig,frame=oldplot.matrix.draw(rows,source,mapping,0)
    fig.set_size_inches(400/72,320/72);meta,ax,cax=fig.axes
    meta.set_position([.015,34/320,.325,249/320]);ax.set_position([.365,34/320,.62,249/320]);cax.set_position([.73,19/320,.24,4.9/320])
    meta.set_zorder(2);meta.patch.set_visible(False)
    for collection in ax.collections:
        if len(collection.get_sizes()):collection.set_sizes(np.full_like(collection.get_sizes(),40.))
    for text in meta.texts:
        if text.get_text()=='European':text.set_text('EA')
        text.set_fontsize(9 if text.get_text() in ['Gene','Cell type','Ancestry'] else 9.5)
    for text in ax.texts:text.set_fontsize(9)
    ax.set_xticks(mapping.x,['Full' if i==0 else f'{v:.2f}' for i,v in enumerate(mapping.tau_L)])
    ax.tick_params(axis='x',labelsize=9,colors='#333')
    for g in [.3,.5,.75]:
        part=mapping[np.isclose(mapping.tau_G,g)]
        ax.text(part.x.mean(),1.065+3.5/249,'Local',transform=ax.get_xaxis_transform(),fontsize=9,ha='center',va='center',clip_on=False)
    for line in ax.lines:
        if np.asarray(line.get_ydata()).shape==(2,) and np.allclose(line.get_ydata(),[1.087,1.087]):line.set_ydata(np.asarray(line.get_ydata())+3/249)
    for leg in fig.legends:
        for text in leg.get_texts():text.set_text({'Retained':'Recovered','Not retained':'Not recovered'}.get(text.get_text(),text.get_text()));text.set_fontsize(8)
    fig.legends[0].set_bbox_to_anchor((.31,8/320));cax.set_xlabel('Recovered effect (log₂FC)',fontsize=7.5)
    fig.canvas.draw()
    header={t.get_text():320-meta.transData.transform(t.get_position())[1]*72/fig.dpi for t in meta.texts if t.get_text() in ['Up-Pan','Up-B']}
    delta=header['Up-B']-header['Up-Pan'];assert 120<delta<128
    final_left_row=frame[frame['column'].eq(0)].sort_values('y').iloc[11].y
    final_left_center=320-meta.transData.transform((0,final_left_row))[1]*72/fig.dpi
    split=(header['Up-B']+final_left_center)/2
    right_top=split-delta
    old=pd.read_csv(OLD/'figures/PANEL_F_DISPLAY_SOURCE.csv')
    comp=frame.merge(old,on=['reference_id','column'],validate='one_to_one',suffixes=('_new','_old'))
    for col in ['logFC','FDR']:np.testing.assert_allclose(comp[col+'_new'],comp[col+'_old'],atol=1e-14,rtol=1e-12,equal_nan=True)
    np.testing.assert_array_equal(comp.retained_new,comp.retained_old)
    frame.to_csv(FIG/'PANEL_G_DISPLAY_SOURCE.csv',index=False)
    save(fig,'Panel_G_native')
    layout.OUT=FIG;page=layout.Page(800,200);src=FIG/'Panel_G_native.pdf';foot=max(split+delta,288.)
    page.place(src,0,0,400,(400,320),(0,0,400,split));page.place(src,400,0,400,(400,320),(0,0,400,right_top))
    page.place(src,400,right_top,400,(400,320),(0,split,400,delta));page.place(src,200,foot-delta+1,400,(400,320),(0,foot,400,320-foot))
    page.save('Panel_G_recovery')

def main_figure():
    comparison_panel();clinical_panels();workflow_panel()
    shutil.copy2(PB,FIG/'Panel_B_retention_surfaces.pdf')
    shutil.copy2(OLD/'figures/Panel_C_minimum_cost.pdf',FIG/'Panel_C_minimum_cost.pdf')
    example_panel()
    layout.OUT=FIG;page=layout.Page(800,1030)
    page.place(FIG/'Panel_A_workflow.pdf',75,12,650,(650,650*1514/7556))
    page.place(FIG/'Panel_B_retention_surfaces.pdf',15,150,350,(370,180))
    page.place(FIG/'Panel_C_minimum_cost.pdf',380,150,405,(400,180))
    page.place(FIG/'Panel_D_cost_and_recovery.pdf',0,345,800,(800,170))
    page.place(FIG/'Panel_E_abundance_IFN.pdf',0,525,440,(440,280))
    page.place(FIG/'Panel_F_IFN_associations.pdf',445,525,350,(350,280))
    page.place(FIG/'Panel_G_recovery.pdf',0,820,800,(800,200))
    for x,y,l in LABELS:page.letter(x,y,l)
    page.tex=[s.replace(r'\fontsize{11}{13}',r'\fontsize{16}{18}') for s in page.tex]
    page.save('Figure_5_SLE_ten_repeats')
    shutil.copy2(FIG/'Figure_5_SLE_ten_repeats.png',FIG/'Figure_5_SLE_ten_repeats_preview.png')
    subprocess.run(['pdftocairo','-png','-r','600','-singlefile',str(FIG/'Figure_5_SLE_ten_repeats.pdf'),str(FIG/'Figure_5_SLE_ten_repeats')],check=True)
    (FIG/'COMPOSITION_AUDIT.json').write_text(json.dumps(dict(page_size_bp=[800,1030],placements=page.records,
        panel_letters=LABELS,source_raster_A_unchanged=True,A_panel_reference_corrected_by_native_overlay=True,source_B_and_C_unchanged=True,
        original_F_now_G_same_24_rows_and_repeat_zero=True,new_comparison_panel_10_repeats=True),indent=2)+'\n')

def supplements():
    d=designs(True)
    metrics=pd.read_csv(OUT/'DE_METRICS_ALL_TEN_REPEATS.csv')
    diff=pd.read_csv(OUT/'PAIRED_RECOVERY_DIFFERENCES.csv');contrasts=pd.read_csv(OUT/'PAIRED_RECOVERY_CONTRASTS.csv')
    mapping=d.set_index('dataset_id').short.to_dict()
    fig,axes=plt.subplots(1,2,figsize=(9.3,3.8));fig.subplots_adjust(left=.09,right=.98,bottom=.21,top=.94,wspace=.3)
    for r in d.itertuples():
        s=metrics[metrics.dataset_id.eq(r.dataset_id)].sort_values('repeat')
        axes[0].plot(s['repeat']+1,s.retention_fraction*100,'o-',lw=1,ms=3,c=COLORS[r.short],label=r.short)
    axes[0].set_xlabel('Downsampling repeat');axes[0].set_ylabel('DE recovery (%)');axes[0].set_xticks([1,3,5,7,10])
    axes[0].legend(frameon=False,ncol=3,fontsize=7,loc='lower left');axes[0].set_ylim(40,90)
    for j,r in enumerate(contrasts.itertuples()):
        s=diff[diff.comparator_id.eq(r.comparator_id)]
        axes[1].scatter(j+np.linspace(-.13,.13,10),s.difference_pp,s=14,color=COLORS[mapping[r.comparator_id]],alpha=.65)
        axes[1].errorbar(j,r.mean_difference_pp,yerr=[[r.mean_difference_pp-r.seed_only_MC_t_CI95_low_pp],
            [r.seed_only_MC_t_CI95_high_pp-r.mean_difference_pp]],fmt='D',ms=4,color='black',capsize=3,lw=1)
    axes[1].axhline(0,color='#888',ls='--',lw=.9)
    axes[1].set_xticks(range(len(contrasts)),[mapping[x] for x in contrasts.comparator_id])
    axes[1].set_ylabel('Comparator minus RMT (percentage points)')
    for i,ax in enumerate(axes):
        ax.text(-.15,1.015,chr(65+i),transform=ax.transAxes,fontweight='bold',fontsize=14)
        for s in ['top','right']:ax.spines[s].set_visible(False)
    fig.text(.73,.025,'Intervals describe seed Monte Carlo variability only',ha='center',fontsize=8)
    save(fig,'Figure_S_ten_repeat_comparisons')
    primary_id=d.loc[d.short.eq('RMT'),'dataset_id'].iloc[0]
    middle_id=d.loc[d.short.eq('Middle'),'dataset_id'].iloc[0]
    paired=metrics[metrics.dataset_id.isin([primary_id,middle_id])].pivot(
        index='repeat',columns='dataset_id',values='retention_fraction').sort_index()*100
    middle_contrast=contrasts[contrasts.comparator_id.eq(middle_id)].iloc[0]
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.8));fig.subplots_adjust(left=.09,right=.98,bottom=.21,top=.92,wspace=.35)
    for rep,row in paired.iterrows():
        axes[0].plot([0,1],[row[primary_id],row[middle_id]],'o-',color='#929AA2',alpha=.6,lw=.8,ms=4)
    axes[0].scatter([0,1],[paired[primary_id].mean(),paired[middle_id].mean()],
        c=[COLORS['RMT'],COLORS['Middle']],marker='D',s=42,zorder=5)
    axes[0].set_xticks([0,1],['RMT','Middle']);axes[0].set_xlim(-.3,1.3);axes[0].set_ylabel('DE recovery (%)')
    delta=paired[middle_id]-paired[primary_id]
    axes[1].axhspan(middle_contrast.seed_only_MC_t_CI95_low_pp,middle_contrast.seed_only_MC_t_CI95_high_pp,
        color='#6E9C8C',alpha=.18)
    axes[1].axhline(0,color='#888',ls='--',lw=.9)
    axes[1].axhline(delta.mean(),color='#447B69',lw=1.2)
    axes[1].scatter(delta.index+1,delta,s=28,color='#447B69')
    axes[1].set_xticks([1,3,5,7,10]);axes[1].set_xlabel('Downsampling repeat')
    axes[1].set_ylabel('Middle minus RMT (percentage points)')
    for i,ax in enumerate(axes):
        ax.text(-.15,1.05,chr(65+i),transform=ax.transAxes,fontweight='bold',fontsize=14)
        for side in ['top','right']:ax.spines[side].set_visible(False)
    fig.text(.53,.035,'Paired seed repeats; band: descriptive 95% interval for mean seed difference, conditional on this cohort',
        ha='center',fontsize=7.5)
    save(fig,'Figure_S_middle_vs_RMT')
    price=pd.read_csv(OLD/'PRICE_SENSITIVITY_RESULTS.csv')
    names=['Primary','Half prep','Double prep','Two reads/pair','85% yield']
    fig,axes=plt.subplots(1,3,figsize=(10,3.7));fig.subplots_adjust(bottom=.28,wspace=.4,left=.08,right=.98,top=.94)
    cost_key='cost_at_own_scenario_prices_EUR' if CURRENT_ONLY else 'cost_reduction_vs_old_same_prices'
    cost_label='Modeled cost (kEUR)' if CURRENT_ONLY else 'Cost reduction vs old (%)'
    for ax,key,label,factor in zip(axes,[cost_key,'S_cells_per_donor','recovery_mean'],
            [cost_label,'Cells per donor','DE recovery (%)'],[.001 if CURRENT_ONLY else 100,1,100]):
        ax.bar(range(5),price[key]*factor,color=['#D9604C']+['#789AB7']*4,
            yerr=100*price.recovery_SD if key=='recovery_mean' else None,capsize=3)
        ax.set_xticks(range(5),names,rotation=35,ha='right',fontsize=8);ax.set_ylabel(label)
        if key=='recovery_mean':ax.set_ylim(0,100)
        for s in ['top','right']:ax.spines[s].set_visible(False)
    fig.text(.53,.025,('Recovery: 3 repeats (mean ± SD); costs use each scenario\'s own prices' if CURRENT_ONLY else
        'Recovery: original 3 repeats (mean ± SD); costs use each scenario\'s own prices'),
        ha='center',fontsize=8)
    save(fig,'Figure_S_reference_price_sensitivity')
    if CURRENT_ONLY:
        price.drop(columns=['old_design_at_own_scenario_prices_EUR','cost_reduction_vs_old_same_prices',
            'budget_fraction_of_original'],errors='ignore').to_csv(OUT/'PRICE_SENSITIVITY_RESULTS_THREE_REPEATS.csv',index=False)
    else:shutil.copy2(OLD/'PRICE_SENSITIVITY_RESULTS.csv',OUT/'PRICE_SENSITIVITY_RESULTS_THREE_REPEATS.csv')
    # All ten selected-design sentinel estimates, keeping effect scales separate.
    effects=pd.read_csv(OUT/'BIOLOGICAL_SENTINEL_EFFECTS_LEGACY_WEIGHTS.csv')
    selected=d[d.short.eq('RMT')].dataset_id.iloc[0]
    fig,axes=plt.subplots(1,3,figsize=(10,3.4));fig.subplots_adjust(left=.07,right=.99,bottom=.24,top=.94,wspace=.42)
    for ax,eps,labels,factor,ylabel in [
        (axes[0],['BIO1_NAIVE_CD4','BIO2_CLASSICAL_MONOCYTE','BIO3_GZMH_CD8'],['Naive CD4 T','Classical mono.','GZMH+ cyto. T'],100,'Adjusted abundance difference (pp)'),
        (axes[1],['BIO4_CM_UP_PAN','BIO5_CM_UP_MONOCYTE'],['Pan-IFN','Monocyte IFN'],1,'Adjusted IFN score difference'),
        (axes[2],['BIO6_IFN_NAIVE_LINK_PAN','BIO7_IFN_NAIVE_LINK_MONOCYTE'],['Pan-IFN','Monocyte IFN'],1,'Combined correlation')]:
        for j,ep in enumerate(eps):
            s=effects[effects.dataset_id.eq(selected)&effects.endpoint_id.eq(ep)&effects.stratum.isin(['meta_IVW','meta_FisherZ'])].sort_values('repeat')
            ref=effects[effects.dataset_id.eq(FULL)&effects.endpoint_id.eq(ep)&effects['repeat'].eq(0)&effects.stratum.isin(['meta_IVW','meta_FisherZ'])].estimate.iloc[0]*factor
            ax.scatter(j+np.linspace(-.13,.13,10),s.estimate*factor,color='#D9604C',s=16)
            ax.plot([j-.25,j+.25],[ref,ref],color='#333',lw=1.3)
        ax.set_xticks(range(len(eps)),labels,rotation=20,ha='right',fontsize=8);ax.set_ylabel(ylabel)
        for side in ['top','right']:ax.spines[side].set_visible(False)
    fig.legend(handles=[Line2D([],[],marker='o',ls='',c='#D9604C',label='Selected design: 10 repeats'),Line2D([],[],c='#333',label='Full reference')],ncol=2,loc='lower center',frameon=False,fontsize=8)
    save(fig,'Figure_S_biology_ten_repeats')
    frontier=pd.read_csv(OUT/'MAIN_FEASIBLE_COST_FRONTIER.csv')
    primary=d[d.short.eq('RMT')].iloc[0]
    f=frontier[frontier.S.le(1800)]
    fig,ax=plt.subplots(figsize=(5.4,3.5));fig.subplots_adjust(left=.15,right=.96,bottom=.17,top=.94)
    ax.plot(f.S,100*(f.cost_EUR/primary.cost_EUR-1),color='#6C4AA0',lw=1.5)
    ax.axhline(1,color='#888',ls=':',lw=.9,label='1% above minimum')
    ax.axhline(5,color='#AAA',ls='--',lw=.9,label='5% above minimum')
    ax.scatter([primary.S_cells_per_donor],[0],marker='*',s=100,color='#D9604C',edgecolors='white',zorder=4)
    ax.annotate('Selected',(primary.S_cells_per_donor,0),xytext=(0,10),textcoords='offset points',
        ha='center',va='bottom',fontsize=8)
    if not CURRENT_ONLY:
        old=d[d.short.eq('Old reads')].iloc[0]
        ax.scatter([old.S_cells_per_donor],[100*(old.cost_EUR/primary.cost_EUR-1)],s=30,color='#7D92A5')
        ax.annotate('Old reads-minimum',(old.S_cells_per_donor,100*(old.cost_EUR/primary.cost_EUR-1)),xytext=(-5,8),ha='right',textcoords='offset points',fontsize=8)
    ax.set_xlabel('Cells per donor');ax.set_ylabel('Cost above minimum (%)');ax.set_ylim(-2,45)
    ax.legend(frameon=False,fontsize=8,loc='upper left')
    for side in ['top','right']:ax.spines[side].set_visible(False)
    save(fig,'Figure_S_cost_frontier_stability')

def export_ppt():
    audit=json.loads((FIG/'COMPOSITION_AUDIT.json').read_text());dest=OUT/'pptx';dest.mkdir(exist_ok=True)
    media=[];records=[]
    for i,r in enumerate(audit['placements']):
        letter='ABCDEFG'[i];src=Path(r['source']);image=dest/f'Panel_{letter}.png'
        if src.suffix=='.png':shutil.copy2(src,image)
        else:subprocess.run(['pdftocairo','-png','-r','600','-singlefile',str(src),str(image.with_suffix(''))],check=True)
        media.append(image.read_bytes())
        with Image.open(image) as im:size=im.size
        records.append(dict(panel=letter,pixel_size=size,placement=r,sha256=hashlib.sha256(media[-1]).hexdigest()))
    with ZipFile(ppt.TEMPLATE) as z:files={n:z.read(n) for n in z.namelist() if not n.startswith('ppt/media/')}
    tree=ET.fromstring(files['ppt/slides/slide1.xml'])
    group=''.join(ET.tostring(child,encoding='unicode') for child in list(tree.find(f'{{{package.P}}}cSld/{{{package.P}}}spTree'))[:2])
    shapes=''.join(ppt.picture(i,'ABCDEFG'[i],r) for i,r in enumerate(audit['placements']))
    shapes+=''.join(ppt.textbox(i+1,x,y,l) for i,(x,y,l) in enumerate(LABELS))
    ns=f'xmlns:p="{package.P}" xmlns:a="{package.A}" xmlns:r="{package.R}"'
    files['ppt/slides/slide1.xml']=f'<p:sld {ns}><p:cSld><p:spTree>{group}{shapes}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'.encode()
    files['ppt/slides/_rels/slide1.xml.rels']=package.rels([('rId1','slideLayout','../slideLayouts/slideLayout1.xml')]+[(f'rId{i+2}','image',f'../media/panel_{i+1}.png') for i in range(7)]).encode()
    presentation=ET.fromstring(files['ppt/presentation.xml']);presentation.set('autoCompressPictures','0')
    size=presentation.find(f'{{{package.P}}}sldSz');size.set('cx',str(ppt.emu(800)));size.set('cy',str(ppt.emu(1030)))
    files['ppt/presentation.xml']=ET.tostring(presentation)
    target=dest/'Figure_5_SLE_ten_repeats_editable_panels.pptx'
    with ZipFile(target,'w',ZIP_DEFLATED) as z:
        for n,b in files.items():z.writestr(n,b)
        for i,b in enumerate(media):z.writestr(f'ppt/media/panel_{i+1}.png',b)
    with ZipFile(target) as z:
        assert z.testzip() is None
        tree=ET.fromstring(z.read('ppt/slides/slide1.xml'))
        assert len(tree.findall(f'.//{{{package.P}}}pic'))==7 and len(tree.findall(f'.//{{{package.P}}}sp'))==7
        ids=[x.get('id') for x in tree.findall(f'.//{{{package.P}}}cNvPr')];assert len(ids)==len(set(ids))
    (dest/'AUDIT.json').write_text(json.dumps(dict(status='PASS',independent_images=7,editable_labels=7,
        render_dpi=600,page_size_bp=[800,1030],source_A_raster_file_unchanged=hashlib.sha256(PA.read_bytes()).hexdigest()==
        'ee5d60425c67419a245386112c7c1c0fb9fcbac3d4fc2657dbc63265e27ae742',
        A_reference_updated_to_E_G=True,panels=records),indent=2)+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['resources','fixed-panels','main','supplements','ppt'],required=True);a=p.parse_args()
    FIG.mkdir(exist_ok=True);style()
    {'resources':resources,'fixed-panels':lambda:(clinical_panels(),example_panel(),workflow_panel()),'main':main_figure,'supplements':supplements,'ppt':export_ppt}[a.stage]()

if __name__=='__main__':main()
