"""Teacher revision: swap C/E content and display existing adjusted-effect P values."""
from pathlib import Path
import hashlib,json,shutil
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import reflow_balanced_manuscript_figures as base

ROOT=base.ROOT
OUT=ROOT/'scinfodesign/outputs/242_sle_figure5_swap_ce_pvalues'
EVALUATION=ROOT/'scinfodesign/outputs/185_sle_retrospective_256_rebuild/evaluation'
FULL='C_FULL_CELLS_FULL_RNA'
OPTIMAL='D_PRIMARY_SELECTED'
AUDIT={}

def geometry(axes):
    return hashlib.sha256(b''.join(
        [np.asarray(ln.get_xydata()).tobytes() for a in axes for ln in a.lines]
        +[np.asarray(c.get_offsets()).tobytes() for a in axes for c in a.collections]
        +[np.asarray(p.vertices).tobytes() for a in axes for c in a.collections for p in c.get_paths()]
    )).hexdigest()

def native_axes(panel,w,h,indices):
    bio=base.old.design.original
    bio.STEP9=EVALUATION
    fig=plt.figure(figsize=(w/72,h/72))
    axes=bio.draw_biology_reproduction(fig,fig.add_gridspec(1,1)[0])
    keep=[axes[i] for i in indices]
    for a in list(fig.axes):
        if a not in keep:fig.delaxes(a)
    before=geometry(keep)
    for a in keep:
        for t in list(a.texts):
            if t.get_text() in ['CROSS-CELL\nASSOCIATION','CELL\nCOMPOSITION','IFN\nEXPRESSION']:
                t.remove()
        leg=a.get_legend()
        if leg:leg.remove()
        a.set_title('');a.set_title('',loc='left')
    return fig,keep,before

def associations():
    w,h=350,350
    fig,axes,before=native_axes('C',w,h,[4,6,5,7])
    rects=[(40,209,128,99),(212,209,128,99),(40,49,128,99),(212,49,128,99)]
    for i,(a,(x,y,aw,ah)) in enumerate(zip(axes,rects)):
        a.set_position([x/w,y/h,aw/w,ah/h])
        a.tick_params(labelsize=8,colors='#333333')
        a.set_xticks([-1,0,1]);a.set_yticks([0,10,20,30])
        a.set_xlabel('Pan-IFN score' if i<2 else 'Monocyte IFN score',fontsize=8)
        a.set_ylabel('Naive CD4 T (%)' if i%2==0 else '',fontsize=9)
        if i%2==0:a.yaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
        for t in a.texts:t.set_fontsize(8)
    axes[0].set_title('Full data',fontsize=10,pad=8)
    axes[1].set_title('Optimal design',fontsize=10,pad=8,color=base.old.design.original.GLOBAL)
    fig.legend(handles=[Line2D([],[],marker='o',linestyle='',color='#E39A26',label='Asian'),
                        Line2D([],[],marker='o',linestyle='',color='#4C78A8',label='European')],
               loc='lower center',ncol=2,fontsize=8,frameon=False,bbox_to_anchor=(.55,.005))
    assert geometry(axes)==before
    AUDIT['C_association_geometry_hash']=before
    fig.savefig(OUT/'SLE_C_associations.pdf');plt.close(fig)

def p_label(value):
    mantissa,exponent=f'{value:.1e}'.split('e')
    return rf'$P={mantissa}\times10^{{{int(exponent)}}}$'

def comparisons():
    w,h=780,245
    fig,axes,before=native_axes('E',w,h,[0,1,2,3])
    table=pd.read_csv(EVALUATION/'BIOLOGICAL_SENTINEL_EFFECTS.csv')
    table=table[table.stratum=='meta_IVW'].set_index(['dataset_id','endpoint_id'])
    rects=[(52,150,310,60),(447,150,310,60),(52,35,310,60),(447,35,310,60)]
    records=[]
    for i,(a,(x,y,aw,ah)) in enumerate(zip(axes,rects)):
        a.set_position([x/w,y/h,aw/w,ah/h])
        a.tick_params(labelsize=8,colors='#333333')
        dataset=FULL if i%2==0 else OPTIMAL
        composition=i<2
        endpoints=(['BIO1_NAIVE_CD4','BIO2_CLASSICAL_MONOCYTE','BIO3_GZMH_CD8'] if composition
                   else ['BIO4_CM_UP_PAN','BIO5_CM_UP_MONOCYTE'])
        for t in list(a.texts):t.remove()
        if composition:
            a.set_xticks([0,1,2],['Naive CD4 T','Classical mono.','GZMH+ cyto. T'])
            a.set_ylabel('Cell abundance (%)',fontsize=8,labelpad=3)
        else:
            a.set_xticks([0,1],['Pan-IFN','Monocyte\nIFN'])
            a.set_ylabel('IFN module score',fontsize=8,labelpad=3)
        a.yaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
        for j,endpoint in enumerate(endpoints):
            row=table.loc[(dataset,endpoint)]
            effect=float(row.estimate)*(100 if composition else 1)
            unit=' pp' if composition else ''
            a.text(j,1.34,f'Δ={effect:+.1f}{unit}',transform=a.get_xaxis_transform(),
                   ha='center',va='top',fontsize=8,fontweight='bold',clip_on=False)
            a.text(j,1.17,p_label(float(row.p)),transform=a.get_xaxis_transform(),
                   ha='center',va='top',fontsize=7.6,clip_on=False)
            records.append(dict(new_panel='E',dataset_id=dataset,endpoint_id=endpoint,
                                estimate=float(row.estimate),se=float(row.se),p=float(row.p),
                                displayed_p=p_label(float(row.p)),n=int(row.n),stratum='meta_IVW'))
    fig.text(207/w,237/h,'Full data',fontsize=10,ha='center')
    fig.text(602/w,237/h,'Optimal design',fontsize=10,ha='center',color=base.old.design.original.GLOBAL)
    for i,a in enumerate(axes):
        if i%2==1:a.set_ylabel('')
    axes[1].legend(handles=[Patch(facecolor='#4C78A8',alpha=.7,label='Healthy'),
                           Patch(facecolor=base.old.design.original.SELECTED,alpha=.7,label='SLE')],
                   loc='upper right',fontsize=7.5,ncol=2,frameon=False,handlelength=1,
                   columnspacing=.7,handletextpad=.3,borderpad=.1)
    assert geometry(axes)==before
    AUDIT['E_comparison_geometry_hash']=before
    AUDIT['E_P_value_source']='BIOLOGICAL_SENTINEL_EFFECTS.csv: meta_IVW rows, existing two-sided Wald P values, no new hypothesis tests or multiple-testing correction.'
    pd.DataFrame(records).to_csv(OUT/'P_VALUES_PLOTTED.csv',index=False)
    fig.savefig(OUT/'SLE_E_comparisons.pdf');plt.close(fig)

def main():
    OUT.mkdir(exist_ok=True)
    base.old.design.original.set_style()
    mpl.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none'})
    associations();comparisons()
    base.split.OUT=OUT
    page=base.split.Page(800,850)
    page.place(ROOT/'scinfodesign/outputs/240_fig3_a_corner/Panel_AB.pdf',15,20,770,(690,190))
    page.letter(20,24,'A');page.letter(444,24,'B')
    page.place(OUT/'SLE_C_associations.pdf',0,245,350,(350,350));page.letter(20,266,'C')
    page.place(ROOT/'scinfodesign/outputs/236_balanced_manuscript_figures/SLE_D.pdf',355,245,440,(440,350));page.letter(365,266,'D')
    page.place(OUT/'SLE_E_comparisons.pdf',10,605,780,(780,245));page.letter(20,624,'E')
    for i,line in enumerate(page.tex):
        if r'\makebox(0,0)[lb]' in line:page.tex[i]=line.replace(r'\fontsize{11}{13}',r'\fontsize{16}{18}')
    page.save('Figure_5_SLE_revised')
    AUDIT.update(status='AWAITING_VISUAL_REVIEW',old_to_new_panel_map={'C':'E','E':'C'},
                 statistics_recomputed=False,p_values_added=10,placements=page.records,
                 manuscript_source_found=False)
    (OUT/'AUDIT.json').write_text(json.dumps(AUDIT,indent=2)+'\n')
    shutil.copy2(__file__,OUT/Path(__file__).name)

if __name__=='__main__':main()
