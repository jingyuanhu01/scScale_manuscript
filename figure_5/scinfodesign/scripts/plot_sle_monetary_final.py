#!/usr/bin/env python3
"""Update approved A–F layout with cost-only design results and full supplements."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.backends.backend_pdf import PdfPages
import revise_sle_figure5_swap_ce_pvalues as teacher
import make_sle_case_publication_figure as biology
import make_sle_edger_plain_style as matrix
from make_sle_edger_compact_matrix import columns
import split_sle_k562_main_figures as layout
from run_sle_reads_aware_planning import required_u,umi_to_reads
from run_sle_monetary_update import OUT,ROOT,A,B,BASE,evaluator
from run_sle_step6_dual_optimization import U_MAX

FIG=OUT/'figures'
FULL='C_FULL_CELLS_FULL_RNA';DISPLAY='D_PRIMARY_SELECTED'
PA=ROOT/'scinfodesign/outputs/303_sle_updated_PA/Panel_A.png'
PB=ROOT/'scinfodesign/outputs/301_sle_information_retention_label/SLE_B_surfaces.pdf'
PURPLE='#6C4AA0';ORANGE='#ED9717';GREEN='#35A36D'

def style():
    biology.set_style()
    plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','font.size':8})

def save(fig,name,dpi=400):
    for ext in ['pdf','svg','png']:fig.savefig(FIG/f'{name}.{ext}',dpi=dpi,facecolor='white')
    plt.close(fig)

def panel_c():
    opt=json.loads((OUT/'MONETARY_OPTIMUM.json').read_text())
    bridge=json.loads((OUT/'PROTOCOL_LOCK.json').read_text())['central_bridge']
    ev=evaluator();s_values=np.unique(np.r_[np.geomspace(50,5000,160),opt['S_cells_per_donor']])
    def depth(m,t):
        u=np.array([required_u(ev,m,float(s),t) for s in s_values])
        good=np.isfinite(u);r=np.full_like(u,np.nan)
        r[good]=umi_to_reads(u[good],bridge['u_infinity'],bridge['k_half_reads_per_cell'])
        return r
    g=depth('global',.75)
    # All local constraints must be attainable, not merely one finite boundary.
    local_raw=np.array([depth(m,.60) for m in ['local_T4_naive','local_CytoT_GZMHplus','local_cM']])
    local=np.max(np.where(np.isfinite(local_raw),local_raw,-np.inf),axis=0)
    local[~np.isfinite(local_raw).all(axis=0)]=np.nan
    fig=plt.figure(figsize=(400/72,180/72));ax=fig.add_axes([63/400,32/180,320/400,132/180])
    minimum=np.maximum(g,local)
    trusted_rmax=float(umi_to_reads(U_MAX,bridge['u_infinity'],bridge['k_half_reads_per_cell']))
    ax.fill_between(s_values,minimum,trusted_rmax,where=np.isfinite(minimum)&(minimum<=trusted_rmax),color='#e5f2ec',alpha=.4,lw=0)
    ax.plot(s_values,g,color=PURPLE,lw=1.55)
    ax.plot(s_values,local,color=ORANGE,lw=1.67)
    r_equal=opt['cost_EUR']/(256*s_values*B)-A/B
    ax.plot(s_values,r_equal,color=GREEN,lw=1.34,dashes=[4,3])
    sx=opt['S_cells_per_donor'];sy=opt['R_read_pairs_per_cell']
    ax.scatter([sx],[sy],marker='*',s=112,c='#E85E4A',edgecolors='white',linewidths=.78,zorder=5)
    ax.annotate('Minimum-cost design',(sx,sy),xytext=(7,8),textcoords='offset points',fontsize=8)
    ax.text(3100,2200,'Local',color=ORANGE,fontsize=8)
    ax.text(160,2200,'Global',color=PURPLE,fontsize=8)
    ax.text(3200,12200,'Feasible region',fontsize=8.4,color='#73857B',ha='center')
    ax.text(200,12400,'Equal\ncost',fontsize=8,color=GREEN)
    ax.set_xlim(0,5000);ax.set_ylim(500,15000)
    ax.set_xticks([0,2500,5000]);ax.set_yticks([500,5000,10000,15000])
    ax.tick_params(labelsize=8,length=3,width=.65,pad=3)
    ax.set_xlabel('Cells per donor',fontsize=9,labelpad=4)
    ax.set_ylabel('Raw GEX read pairs per cell',fontsize=9,labelpad=4)
    ax.grid(False)
    for spine in ['top','right']:ax.spines[spine].set_visible(False)
    pd.DataFrame(dict(S=s_values,global_requirement_R=g,local_requirement_R=local,equal_cost_R=r_equal)).to_csv(FIG/'PANEL_C_CURVE_SOURCE.csv',index=False)
    save(fig,'Panel_C_minimum_cost')

def panels_de():
    teacher.EVALUATION=OUT/'figure_evaluation'
    fig,axes,_=teacher.native_axes('D',440,320,[0,1,2,3])
    table=pd.read_csv(teacher.EVALUATION/'BIOLOGICAL_SENTINEL_EFFECTS.csv')
    pvals=table[table.stratum.eq('meta_IVW')].set_index(['dataset_id','endpoint_id'])
    records=[]
    for i,(ax,(x,y,w,h)) in enumerate(zip(axes,[(46,186,174,92),(250,186,174,92),(46,47,174,99),(250,47,174,99)])):
        ax.set_position([x/440,y/320,w/440,h/320]);ax.tick_params(labelsize=8,colors='#333333')
        for t in list(ax.texts):t.remove()
        if i<2:
            ax.set_xticks([0,1,2],['Naive\nCD4 T','Classical\nmono.','GZMH+\ncyto. T'])
            ax.set_ylabel('Cell abundance (%)' if i==0 else '',fontsize=8,labelpad=3)
            ax.set_yticks([0,20,40,60]);eps=['BIO1_NAIVE_CD4','BIO2_CLASSICAL_MONOCYTE','BIO3_GZMH_CD8']
        else:
            ax.set_xticks([0,1],['Pan-IFN','Monocyte\nIFN'])
            ax.set_ylabel('IFN module score' if i==2 else '',fontsize=8,labelpad=3)
            eps=['BIO4_CM_UP_PAN','BIO5_CM_UP_MONOCYTE']
        dataset=FULL if i%2==0 else DISPLAY
        for j,ep in enumerate(eps):
            p=float(pvals.loc[(dataset,ep),'p'])
            ax.text(j,1.23 if i<2 else 1.12,teacher.p_label(p),transform=ax.get_xaxis_transform(),
                    ha='center',va='top',fontsize=6.5,clip_on=False)
            records.append(dict(panel='D',dataset_id=dataset,endpoint_id=ep,p=p))
    for x,label in [(133,'Full data'),(337,'Selected design')]:
        fig.text(x/440,310/320,label,fontsize=10,fontweight='bold',ha='center',color='black')
    axes[1].legend(handles=[Patch(facecolor='#4C78A8',alpha=.7,label='Healthy'),Patch(facecolor=biology.SELECTED,alpha=.7,label='SLE')],
        loc='upper right',fontsize=8,ncol=2,frameon=False,handlelength=1,columnspacing=.7,handletextpad=.3,borderpad=.1)
    pd.DataFrame(records).to_csv(FIG/'P_VALUES_PLOTTED.csv',index=False)
    save(fig,'Panel_D_abundance_IFN')
    fig,axes,_=teacher.native_axes('E',350,320,[4,6,5,7])
    for i,(ax,(x,y,w,h)) in enumerate(zip(axes,[(40,186,128,99),(212,186,128,99),(40,47,128,99),(212,47,128,99)])):
        ax.set_position([x/350,y/320,w/350,h/320]);ax.tick_params(labelsize=8,colors='#333333')
        ax.set_xticks([-1,0,1]);ax.set_yticks([0,10,20,30])
        ax.set_xlabel('Pan-IFN score' if i<2 else 'Monocyte IFN score',fontsize=8)
        ax.set_ylabel('Naive CD4 T (%)' if i%2==0 else '',fontsize=9)
        for t in ax.texts:t.set_fontsize(8)
    for ax in axes[:2]:ax.set_title('')
    for x,label in [(104,'Full data'),(276,'Selected design')]:
        fig.text(x/350,310/320,label,fontsize=10,fontweight='bold',ha='center',color='black')
    fig.legend(handles=[Line2D([],[],marker='o',ls='',color='#E39A26',label='Asian'),Line2D([],[],marker='o',ls='',color='#4C78A8',label='European American')],
        loc='lower center',ncol=2,fontsize=7.5,frameon=False,bbox_to_anchor=(.55,.005))
    save(fig,'Panel_E_IFN_associations')

def panel_f():
    source=pd.read_csv(OUT/'de/FIGURE_DISPLAY_SOURCE_ALL_REPEATS.csv')
    rows=pd.read_csv(OUT/'de/DISPLAY_ROWS_LOCK.csv').sort_values('display_row')
    rows=rows[~rows.module.eq('Unassigned')].reset_index(drop=True)
    designs=pd.read_csv(OUT/'THRESHOLD_DESIGNS.csv');mapping=columns(designs)
    assert len(rows)==24
    fig,frame=matrix.draw(rows,source,mapping,0)
    fig.set_size_inches(400/72,320/72)
    meta,ax,cax=fig.axes
    meta.set_position([.015,34/320,.325,249/320]);ax.set_position([.365,34/320,.62,249/320]);cax.set_position([.73,19/320,.24,4.9/320])
    # The longer ancestry label extends into the empty margin of the matrix
    # axes. Draw metadata above its white axes patch, not underneath it.
    meta.set_zorder(2);meta.patch.set_visible(False)
    for collection in ax.collections:
        if len(collection.get_sizes()):collection.set_sizes(np.full_like(collection.get_sizes(),40.))
    for t in meta.texts:
        t.set_fontsize(7 if t.get_text() in ['Gene','Cell type','Ancestry'] else 8)
        if t.get_text()=='European':
            t.set_text('European American');t.set_fontsize(6.5)
    for t in ax.texts:
        t.set_fontsize(8)
        if t.get_text().startswith('Global ='):t.set_y(1.13)
    ax.set_xticks(mapping.x,['Full' if i==0 else f'{v:.2f}' for i,v in enumerate(mapping.tau_L)])
    ax.tick_params(axis='x',labelsize=7.5,colors='#333333')
    for g in [.3,.5,.75]:
        part=mapping[np.isclose(mapping.tau_G,g)]
        ax.text(part.x.mean(),1.065+3.5/249,'Local',transform=ax.get_xaxis_transform(),fontsize=7.5,ha='center',va='center',clip_on=False)
    for ln in ax.lines:
        if np.asarray(ln.get_ydata()).shape==(2,) and np.allclose(ln.get_ydata(),[1.087,1.087]):ln.set_ydata(np.asarray(ln.get_ydata())+3/249)
    for leg in fig.legends:
        for t in leg.get_texts():t.set_text({'Retained':'Recovered','Not retained':'Not recovered'}.get(t.get_text(),t.get_text()));t.set_fontsize(8)
    fig.legends[0].set_bbox_to_anchor((.31,8/320));cax.set_xlabel('Recovered effect (log₂FC)',fontsize=7)
    fig.canvas.draw()
    header={t.get_text():320-meta.transData.transform(t.get_position())[1]*72/fig.dpi for t in meta.texts if t.get_text() in ['Up-Pan','Up-B']}
    delta=header['Up-B']-header['Up-Pan'];assert 120<delta<128
    frame.to_csv(FIG/'PANEL_F_DISPLAY_SOURCE.csv',index=False)
    save(fig,'Panel_F_native')
    layout.OUT=FIG;page=layout.Page(800,200);src=FIG/'Panel_F_native.pdf';split=37+delta;foot=37+2*delta
    page.place(src,0,0,400,(400,320),(0,0,400,split))
    page.place(src,400,0,400,(400,320),(0,0,400,37))
    page.place(src,400,37,400,(400,320),(0,split,400,delta))
    page.place(src,200,split+1,400,(400,320),(0,foot,400,320-foot))
    page.save('Panel_F_recovery')

def compose():
    # Same native dimensions and placements as approved version303.
    layout.OUT=FIG;page=layout.Page(800,912)
    page.place(PA,23.025303400052792,24,753.9493931998944,(7556,1514))
    page.place(PB,15,185,370,(370,180))
    page.place(FIG/'Panel_C_minimum_cost.pdf',385,185,400,(400,180))
    page.place(FIG/'Panel_D_abundance_IFN.pdf',0,373,440,(440,320))
    page.place(FIG/'Panel_E_IFN_associations.pdf',445,373,350,(350,320))
    page.place(FIG/'Panel_F_recovery.pdf',0,704,800,(800,200))
    for x,y,l in [(20,20,'A'),(20,197,'B'),(444,197,'C'),(20,394,'D'),(465,394,'E'),(20,719,'F')]:page.letter(x,y,l)
    page.tex=[s.replace(r'\fontsize{11}{13}',r'\fontsize{16}{18}') for s in page.tex]
    page.save('Figure_5_SLE_monetary_cost')
    shutil.copy2(FIG/'Figure_5_SLE_monetary_cost.png',FIG/'Figure_5_SLE_monetary_cost_preview.png')
    subprocess.run(['pdftocairo','-png','-r','600','-singlefile',
        str(FIG/'Figure_5_SLE_monetary_cost.pdf'),str(FIG/'Figure_5_SLE_monetary_cost')],check=True)
    (FIG/'COMPOSITION_AUDIT.json').write_text(json.dumps(dict(page_size_bp=[800,912],placements=page.records,
        old_figure_not_overwritten=True,Panel_A_unchanged=True,Panel_B_illustrative_unchanged=True,
        all_new_results_primary_repeat=0,F_display_rows_unchanged=24,final_png_dpi=600),indent=2)+'\n')

def supplements():
    table=pd.read_csv(OUT/'ALL_DESIGN_RESULTS.csv');grid=table[table.tau_G.notna()]
    primary=table[table.role.eq('primary_cost_optimum')].iloc[0]
    old=table[table.role.eq('old_reference')].iloc[0]
    chosen=table[table.role.isin(['primary_cost_optimum','old_reference','equal_cost_baseline'])].copy()
    labels={'primary_cost_optimum':'Cost-optimal','old_reference':'Reads-optimal'}
    chosen['label']=[labels.get(r.role,{'cells_priority':'Cells-first','depth_priority':'Depth-first','balanced_log_midpoint':'Middle allocation'}.get(r.threshold_id,r.threshold_id)) for r in chosen.itertuples()]
    fig,axes=plt.subplots(2,2,figsize=(9.4,7.3));fig.subplots_adjust(left=.09,right=.98,bottom=.12,top=.95,wspace=.34,hspace=.4)
    x=np.arange(len(chosen));cols=['#E15D4E' if r.role=='primary_cost_optimum' else '#789AB7' for r in chosen.itertuples()]
    axes[0,0].bar(x,256*chosen.S_cells_per_donor*A/1000,label='Preparation',color='#7E6AAF')
    axes[0,0].bar(x,chosen.planned_read_pairs*B/1000,bottom=256*chosen.S_cells_per_donor*A/1000,label='Sequencing',color='#E8A13B')
    axes[0,0].set_ylabel('Modeled allocated cost (kEUR)');axes[0,0].legend(frameon=False,fontsize=8)
    axes[0,1].bar(x,100*chosen.recovery_mean,yerr=100*chosen.recovery_SD,color=cols,capsize=3)
    axes[0,1].set_ylabel('DE associations recovered (%)');axes[0,1].set_ylim(0,100)
    for ax in axes[0]:ax.set_xticks(x,chosen.label,rotation=25,ha='right',fontsize=8)
    for i,m in enumerate(['global','local_T4_naive','local_CytoT_GZMHplus','local_cM']):
        axes[1,0].plot(x,chosen['predicted_RI_'+m],marker=['o','s','^','D'][i],lw=1.2,label=['Global','Naive CD4 T','GZMH+ cyto. T','Classical mono.'][i])
    axes[1,0].axhline(.60,ls=':',c='#777',lw=.8);axes[1,0].axhline(.75,ls='--',c='#aaa',lw=.8)
    axes[1,0].set_ylabel('Predicted information retention');axes[1,0].set_xticks(x,chosen.label,rotation=25,ha='right',fontsize=8)
    axes[1,0].legend(frameon=False,fontsize=7,ncol=2,loc='lower left');axes[1,0].set_ylim(.35,1)
    for g,color in zip([.3,.5,.75],['#6E9B8D','#C09D5C','#6785B4']):
        f=grid[np.isclose(grid.tau_G,g)].sort_values('cost_EUR')
        axes[1,1].errorbar(f.cost_EUR/1000,100*f.recovery_mean,yerr=100*f.recovery_SD,fmt='o-',color=color,capsize=3,label=f'Global {g:.2f}')
    axes[1,1].set_xlabel('Modeled allocated cost (kEUR)');axes[1,1].set_ylabel('DE associations recovered (%)');axes[1,1].set_ylim(0,100)
    axes[1,1].legend(frameon=False,fontsize=8)
    for i,ax in enumerate(axes.flat):
        ax.text(-.12,1.04,chr(65+i),transform=ax.transAxes,fontsize=15,fontweight='bold')
        for side in ['top','right']:ax.spines[side].set_visible(False)
    save(fig,'Figure_S_cost_comparisons')
    # All three grid repeats, using identical frozen display rows.
    source=pd.read_csv(OUT/'de/FIGURE_DISPLAY_SOURCE_ALL_REPEATS.csv')
    rows=pd.read_csv(OUT/'de/DISPLAY_ROWS_LOCK.csv');rows=rows[~rows.module.eq('Unassigned')].reset_index(drop=True)
    mapping=columns(table)
    with PdfPages(FIG/'Figure_S_recovery_all_repeats.pdf') as pdf:
        for rep in range(3):
            fig,_=matrix.draw(rows,source,mapping,rep,title=f'Downsampling repeat {rep+1}')
            fig.axes[0].set_zorder(2);fig.axes[0].patch.set_visible(False)
            for text in fig.axes[0].texts:
                if text.get_text()=='European':text.set_text('European American');text.set_fontsize(6.5)
            for leg in fig.legends:
                for t in leg.get_texts():t.set_text(t.get_text().replace('Not retained','Not recovered').replace('Retained','Recovered'))
            fig.axes[2].set_xlabel('Recovered effect (log₂FC)',fontsize=7.7)
            pdf.savefig(fig,facecolor='white');plt.close(fig)
    # Primary cost and depth/price sensitivity are all disclosed.
    sensitivity=table[table.role.isin(['primary_cost_optimum','price_sensitivity'])].copy()
    fig,axes=plt.subplots(1,3,figsize=(10,3.5));names=sensitivity.threshold_id.replace({
        'G0.75_L0.60':'Primary','cell_half':'Half prep price','cell_double':'Double prep price',
        'read_units_x2':'Two reads per pair','retained_yield_085':'85% retained yield'}).tolist()
    for ax,key,label,factor in zip(axes,['S_cells_per_donor','R_read_pairs_per_cell','recovery_mean'],['Cells per donor','GEX read pairs per cell','DE recovery (%)'],[1,1,100]):
        ax.bar(np.arange(len(sensitivity)),sensitivity[key]*factor,
            yerr=sensitivity.recovery_SD*100 if key=='recovery_mean' else None,capsize=3,
            color=['#D9604C']+['#769AB1']*(len(sensitivity)-1))
        ax.set_xticks(np.arange(len(sensitivity)),names,rotation=38,ha='right',fontsize=8);ax.set_ylabel(label)
        if key=='recovery_mean':ax.set_ylim(0,100)
        for side in ['top','right']:ax.spines[side].set_visible(False)
    fig.tight_layout();save(fig,'Figure_S_price_sensitivity')

def uncertainty():
    table=pd.read_csv(OUT/'THRESHOLD_DESIGNS.csv')
    selected=table[table.role.isin(['primary_cost_optimum','old_reference','equal_cost_baseline'])].copy()
    aliases={'primary_cost_optimum':'Cost-optimal','old_reference':'Reads-optimal'}
    names=[aliases.get(r.role,{'cells_priority':'Cells-first','depth_priority':'Depth-first',
        'balanced_log_midpoint':'Middle allocation'}.get(r.threshold_id,r.threshold_id)) for r in selected.itertuples()]
    data=pd.read_csv(OUT/'INFORMATION_AND_FIXED_SCORE_METRICS.csv')
    intervals=pd.read_csv(OUT/'INFORMATION_PAIRED_INTERVALS.csv')
    fig,axes=plt.subplots(2,2,figsize=(9.2,7.2))
    fig.subplots_adjust(left=.09,right=.98,bottom=.18,top=.94,hspace=.5,wspace=.3)
    modes=['global','local_T4_naive','local_CytoT_GZMHplus','local_cM']
    for i,(ax,mode,title) in enumerate(zip(axes.flat,modes,['Global','Naive CD4 T','GZMH+ cytotoxic T','Classical monocytes'])):
        for j,row in enumerate(selected.itertuples()):
            f=data[data.dataset_id.eq(row.dataset_id)&data['mode'].eq(mode)].sort_values('repeat')
            c=intervals[intervals.dataset_id.eq(row.dataset_id)&intervals['mode'].eq(mode)&intervals['repeat'].eq(0)].iloc[0]
            main=float(f[f['repeat'].eq(0)].observed_retention_vs_Full.iloc[0])
            # Interval endpoints may not contain the plug-in point. Draw the
            # interval directly rather than coercing negative yerr to zero.
            ax.plot([j,j],[c.retention_vs_Full_CI95_low,c.retention_vs_Full_CI95_high],color='#5C6773',lw=1)
            ax.plot([j-.07,j+.07],[c.retention_vs_Full_CI95_low]*2,color='#5C6773',lw=1)
            ax.plot([j-.07,j+.07],[c.retention_vs_Full_CI95_high]*2,color='#5C6773',lw=1)
            for k,v in enumerate(f.observed_retention_vs_Full):
                ax.scatter(j+(k-1)*.08,v,marker=['o','s','^'][k],s=30,
                    color='#D9604C' if row.role=='primary_cost_optimum' else '#5988AA',zorder=3)
        ax.axhline(1,color='#9D9D9D',lw=.8,ls='--')
        ax.set_title(title,fontsize=10);ax.set_xticks(np.arange(len(names)),names,rotation=25,ha='right',fontsize=8)
        ax.set_ylabel('Observed information / Full')
        ax.text(-.12,1.08,chr(65+i),transform=ax.transAxes,fontweight='bold',fontsize=14)
        for side in ['top','right']:ax.spines[side].set_visible(False)
    fig.legend(handles=[Line2D([],[],marker=m,ls='',color='#5988AA',label=f'Repeat {i+1}') for i,m in enumerate(['o','s','^'])]
        +[Line2D([],[],color='#5C6773',lw=1,label='95% paired bootstrap interval (repeat 1)')],
        ncol=4,loc='lower center',bbox_to_anchor=(.54,.012),frameon=False,fontsize=7.5)
    save(fig,'Figure_S_observed_information')
    # Keep explicit source data and scope of interval estimation together.
    data[data.dataset_id.isin(selected.dataset_id)].merge(intervals,on=['dataset_id','repeat','mode'],
        validate='one_to_one').to_csv(OUT/'TABLE_S6_INFORMATION_AND_INTERVALS.csv',index=False)
    (FIG/'UNCERTAINTY_FIGURE_NOTES.txt').write_text(
        'Observed plug-in information normalized by the Full plug-in value; not the model retention requirement.\n'
        'Circle, square and triangle mark downsampling repeats 1, 2 and 3.\n'
        'Vertical bars: percentile 95% paired-donor bootstrap intervals for repeat 1 (1000 draws).\n'
        'Intervals and repeat variability are distinct and are not pooled.\n'
        'Values above one are proxy estimation variability, not evidence of new information.\n')
    fig,axes=plt.subplots(2,2,figsize=(9.2,7.2))
    fig.subplots_adjust(left=.09,right=.98,bottom=.18,top=.94,hspace=.45,wspace=.3)
    for i,(ax,mode,title) in enumerate(zip(axes.flat,modes,['Global','Naive CD4 T','GZMH+ cytotoxic T','Classical monocytes'])):
        full_auc=float(data[data['mode'].eq(mode)].fixed_pilot_score_AUC_Full.iloc[0])
        for j,row in enumerate(selected.itertuples()):
            f=data[data.dataset_id.eq(row.dataset_id)&data['mode'].eq(mode)].sort_values('repeat')
            for k,v in enumerate(f.fixed_pilot_score_AUC):
                ax.scatter(j+(k-1)*.08,v,marker=['o','s','^'][k],s=30,
                    color='#D9604C' if row.role=='primary_cost_optimum' else '#5988AA',zorder=3)
        ax.axhline(full_auc,color='#777',ls='--',lw=1,label='Full reference')
        ax.axhline(.5,color='#bbb',ls=':',lw=.8,label='Chance')
        ax.set_ylim(0,1);ax.set_ylabel('Frozen pilot-score AUC')
        ax.set_title(title,fontsize=10);ax.set_xticks(np.arange(len(names)),names,rotation=25,ha='right',fontsize=8)
        ax.text(-.12,1.08,chr(65+i),transform=ax.transAxes,fontweight='bold',fontsize=14)
        for side in ['top','right']:ax.spines[side].set_visible(False)
    fig.legend(handles=[Line2D([],[],marker=m,ls='',color='#5988AA',label=f'Repeat {i+1}') for i,m in enumerate(['o','s','^'])]
        +[Line2D([],[],color='#777',ls='--',lw=1,label='Full reference'),Line2D([],[],color='#bbb',ls=':',lw=.8,label='Chance')],
        ncol=5,loc='lower center',bbox_to_anchor=(.52,.012),frameon=False,fontsize=7.5)
    save(fig,'Figure_S_frozen_pilot_score_AUC')

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['curves','biology','main','supplements','uncertainty'],required=True);a=p.parse_args()
    FIG.mkdir(exist_ok=True);style()
    if a.stage=='curves':panel_c()
    elif a.stage=='biology':panels_de()
    elif a.stage=='main':panel_f();compose()
    elif a.stage=='supplements':supplements()
    else:uncertainty()

if __name__=='__main__':main()
