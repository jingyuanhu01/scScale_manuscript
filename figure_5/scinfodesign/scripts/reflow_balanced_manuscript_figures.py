"""Native portrait reflow; scientific coordinates and retained calls preserved."""
from pathlib import Path
import json,re,copy,hashlib,shutil,sys
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import split_sle_k562_main_figures as split
import reflow_content_driven_compact_layout as old
import compose_two_case_efg_latest as vector

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'scinfodesign/outputs/236_balanced_manuscript_figures'
NS={'s':'http://www.w3.org/2000/svg'}
PKG=ROOT/'CASE2_EFG_LATEST_20260921_PACKAGE'
AUDIT={}

def biology():
    bio=old.design.original;bio.STEP9=old.PLAN.parent/'evaluation'
    for panel in ['C','E']:
        fw,fh=(780,215) if panel=='C' else (350,350)
        fig=plt.figure(figsize=(fw/72,fh/72));axes=bio.draw_biology_reproduction(fig,fig.add_gridspec(1,1)[0])
        chosen=axes[:4] if panel=='C' else [axes[4],axes[6],axes[5],axes[7]]
        def digest():
            return hashlib.sha256(b''.join([np.asarray(ln.get_xydata()).tobytes() for a in chosen for ln in a.lines]+
                [np.asarray(c.get_offsets()).tobytes() for a in chosen for c in a.collections])).hexdigest()
        before=digest()
        for a in list(fig.axes):
            if a not in chosen:fig.delaxes(a)
        rects=([(52,127,310,65),(447,127,310,65),(52,28,310,65),(447,28,310,65)] if panel=='C' else
               [(40,209,128,99),(212,209,128,99),(40,49,128,99),(212,49,128,99)])
        for a,(x,y,w,h) in zip(chosen,rects):
            a.set_position([x/fw,y/fh,w/fw,h/fh]);a.tick_params(labelsize=8,colors='#333333')
            a.xaxis.label.set_fontsize(9);a.yaxis.label.set_fontsize(9)
            for t in list(a.texts):
                if t.get_text() in ['CROSS-CELL\nASSOCIATION','CELL\nCOMPOSITION','IFN\nEXPRESSION']:t.remove()
                else:t.set_fontsize(8)
        chosen[0].set_title('Full data',fontsize=10,pad=8)
        chosen[1].set_title('Optimal design',fontsize=10,pad=8,color=bio.GLOBAL)
        if panel=='C':
            chosen[0].set_ylabel('Cell abundance (%)',fontsize=9)
            chosen[2].set_ylabel('IFN module score',fontsize=9)
        if panel=='E':
            for i,a in enumerate(chosen):
                a.set_xticks([-1,0,1]);a.set_yticks([0,10,20,30])
                a.set_xlabel('Pan-IFN score' if i<2 else 'Monocyte IFN score',fontsize=8)
            chosen[2].yaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
            chosen[2].set_ylabel('Naive CD4 T (%)',fontsize=9)
            leg=chosen[-1].get_legend()
            if leg:leg.remove()
            fig.legend(handles=[Line2D([],[],marker='o',linestyle='',color='#E39A26',label='Asian'),
                                Line2D([],[],marker='o',linestyle='',color='#4C78A8',label='European')],
                       loc='lower center',ncol=2,fontsize=8,frameon=False,bbox_to_anchor=(.55,.005))
        assert before==digest();AUDIT['SLE_'+panel+'_coordinate_hash']=before
        fig.savefig(OUT/f'SLE_{panel}.pdf');plt.close(fig)

def sle_matrix():
    m=old.matrix;source=pd.read_csv(m.SOURCE/'FIGURE_DISPLAY_SOURCE_ALL_REPEATS.csv')
    rows=pd.read_csv(m.SOURCE/'DISPLAY_ROWS_LOCK.csv').sort_values('display_row')
    rows=rows[rows.module!='Unassigned'].reset_index(drop=True)
    fig,frame=m.draw(rows,source,m.columns(pd.read_csv(m.SOURCE/'THRESHOLD_DESIGNS.csv')),0)
    fig.set_size_inches(440/72,350/72)
    meta,ax,cax=fig.axes
    meta.set_position([.015,.105,.325,.77]);ax.set_position([.365,.105,.62,.77])
    for t in meta.texts:t.set_fontsize(7 if t.get_text() in ['Gene','Cell type','Ancestry'] else 8)
    for t in ax.texts:
        t.set_fontsize(8)
        if t.get_text().startswith('Global ='):t.set_y(1.13)
    ax.tick_params(axis='x',labelsize=6.8,colors='#333333')
    cax.set_position([.73,.057,.24,.014]);cax.xaxis.label.set_fontsize(7)
    fig.legends[0].set_bbox_to_anchor((.31,.025))
    for t in fig.legends[0].texts:t.set_fontsize(7.5)
    ref=pd.read_csv(ROOT/'scinfodesign/outputs/233_split_SLE_K562/SLE_D_DISPLAY_SOURCE.csv')
    cmp=frame.merge(ref,on=['reference_id','column'],suffixes=('_new','_old'),validate='one_to_one')
    for field in ['logFC','FDR']:np.testing.assert_allclose(cmp[field+'_new'],cmp[field+'_old'],rtol=1e-12,atol=1e-15,equal_nan=True)
    np.testing.assert_array_equal(cmp.retained_new,cmp.retained_old)
    AUDIT['SLE_D_verified_points']=len(cmp)
    fig.savefig(OUT/'SLE_D.pdf');plt.close(fig)

def k_design():
    sys.path.insert(0,str(ROOT/'case3_v11_portable_20260919/scripts'))
    from draw_current_design_panel import draw_design
    fig=plt.figure(figsize=(270/72,215/72));a=fig.add_axes([.25,.19,.71,.72])
    AUDIT['K562_A']=draw_design(a)
    a.tick_params(labelsize=8)
    a.set_xlabel('Mean cells/perturbation',fontsize=9)
    a.set_ylabel('GEX read pairs/cell (×10³)',fontsize=9,labelpad=3)
    a.set_yticks([10,20,30,40,50,60,70],[str(v) for v in [10,20,30,40,50,60,70]])
    a.grid(False);a.spines[['top','right']].set_visible(False)
    for c in a.collections:
        if hasattr(c,'get_sizes'):c.set_sizes(c.get_sizes()*1.3)
    for t in a.texts:
        t.set_fontsize(8)
        if t.get_text()=='Full data':t.set_position((-4,9));t.set_ha('right')
    for t in a.get_legend().texts:t.set_fontsize(7.5)
    fig.savefig(OUT/'K562_A.pdf');plt.close(fig)

def k_density():
    vector.OUT=OUT;r,checks=vector.make_e()
    for t in r.findall('.//s:text',NS):
        if (t.text or '').startswith('E   '):t.text=''
        t.set('font-size',str(float(t.get('font-size','7'))*1.16))
    p=OUT/'K562_B.svg';ET.ElementTree(r).write(p,encoding='utf-8',xml_declaration=True)
    vector.svg_pdf(p,OUT/'K562_B.pdf',335,177);AUDIT['K562_B_curve_audit']=checks

def k_heatmap():
    src=ROOT/'CASE3_MODULE_HEATMAP_LATEST_V9_PACKAGE/figures'
    frame=pd.read_csv(src/'BINARY_VALUES.csv');keys=[f'budget_{b}' for b in range(10,100,10)]+['Full']
    raw=pd.read_csv(src/'HEATMAP_VALUES.csv');values=frame[keys].to_numpy(int)
    np.testing.assert_array_equal(values,(raw[keys].to_numpy()/raw[['Full']].to_numpy()>=.9).astype(int))
    fig=plt.figure(figsize=(440/72,490/72))
    ax=fig.add_axes([.58,.025,.35,.915]);ref=fig.add_axes([.945,.025,.039,.915],sharey=ax)
    import textwrap
    labels=frame.module.tolist()
    for a,v in [(ax,values[:,:9]),(ref,values[:,9:])]:
        a.imshow(v,cmap=ListedColormap(['white','#2b78b5']),vmin=0,vmax=1,aspect='auto',interpolation='nearest')
        n=v.shape[1]
        a.hlines(np.arange(-.5,52,1),-.5,n-.5,colors='#dbe1e6',linewidth=.4)
        a.vlines(np.arange(-.5,n,1),-.5,51.5,colors='#dbe1e6',linewidth=.4)
        a.tick_params(length=0,pad=3,colors='#333333');a.xaxis.tick_top()
        for sp in a.spines.values():sp.set_visible(False)
    ax.set_xticks(range(9),[f'{b}%' for b in range(10,100,10)],fontsize=7,rotation=65,ha='left')
    ref.set_xticks([0],['Full'],fontsize=7)
    ax.set_yticks(range(52),labels,fontsize=7.2);ref.tick_params(axis='y',labelleft=False)
    for t in ax.get_yticklabels():t.set_linespacing(.95)
    fig.savefig(OUT/'K562_C.pdf');plt.close(fig);AUDIT['K562_C_verified_states']=520

def k_matrices():
    root=ET.parse(PKG/'Panel_F/Panel_F.svg').getroot()
    record=json.loads((PKG/'verification/Panel_F.json').read_text());genes=record['gene_order']
    colors=[]
    for g in root.findall('.//s:g',NS):
        if g.get('id','').startswith('QuadMesh_'):
            cc=[re.search(r'fill: (#[\da-fA-F]+)',n.get('style',''))[1] for n in g.findall('s:path',NS)]
            if len(cc)==625:colors.append(cc)
    assert len(colors)==4
    fig=plt.figure(figsize=(425/72,445/72))
    from matplotlib.colors import to_rgba
    for i,(cc,budget) in enumerate(zip(colors,[10,30,50,70])):
        x=40+204*(i%2);y=260 if i<2 else 50
        a=fig.add_axes([x/425,y/445,165/425,165/445])
        arr=np.array([to_rgba(c) for c in cc]).reshape(25,25,4)
        a.imshow(arr,interpolation='nearest',origin='upper',aspect='equal')
        a.set_xticks(range(25),genes,rotation=90,fontsize=6.2)
        a.set_yticks(range(25),genes if i%2==0 else ['']*25,fontsize=6.2)
        a.tick_params(length=0,pad=1.5,colors='#333333')
        a.set_xticks(np.arange(-.5,25),minor=True);a.set_yticks(np.arange(-.5,25),minor=True)
        a.grid(which='minor',color='#dbe1e6',linewidth=.3);a.tick_params(which='minor',length=0)
        a.set_title(f'{budget}% Budget',fontsize=9,pad=5)
        for sp in a.spines.values():sp.set_visible(False)
        a.plot([-.5,24.5],[-.5,24.5],color='white',lw=.7,ls='--')
    fig.legend(handles=[Line2D([],[],marker='s',linestyle='',color='#8CAECB',label='Same cluster'),
                        Line2D([],[],marker='s',linestyle='',color='#E9918B',label='Lost grouping')],
               loc='lower center',ncol=2,fontsize=7,frameon=False,bbox_to_anchor=(.56,-.01))
    fig.savefig(OUT/'K562_D.pdf');plt.close(fig)
    AUDIT['K562_D_source_cells']=2500;AUDIT['K562_D_note']='All 625 fill colors per panel copied unchanged from approved vector mesh; no clustering rerun.'

def k_stress():
    source=ET.parse(PKG/'Panel_G/Panel_G.svg').getroot()
    coordinates=[]
    for n in source.findall('.//s:text',NS):
        text=n.text or ''
        if text.startswith('G  '):n.text='';continue
        style=n.get('style','');m=re.search(r'([\\d.]+)px',style)
        if m:
            fs=float(m[1]);new=10 if fs<=9 else 12
            if text in ['Full data','Budget','Score unavailable']:new=8.5
            n.set('style',style[:m.start()]+f'{new}px'+style[m.end():])
        if text.startswith('HSPA5') and n.get('x'):
            n.set('x',str(float(n.get('x'))-15));n.attrib.pop('transform',None)
    for g in source.findall('.//s:g',NS):
        if g.get('id','').startswith('PathCollection_'):
            for n in g.findall('.//s:use',NS):
                x=float(n.get('x'));y=float(n.get('y'));coordinates.append([x,y])
                n.set('transform',f'translate({x} {y}) scale(1.35) translate({-x} {-y})')
    w,h=map(float,source.get('viewBox').split()[2:])
    path=OUT/'K562_E.svg';ET.ElementTree(source).write(path,encoding='utf-8',xml_declaration=True)
    vector.svg_pdf(path,OUT/'K562_E.pdf',w,h)
    AUDIT['K562_E_dimensions']=[w,h]
    AUDIT['K562_E_markers']=len(coordinates)
    AUDIT['K562_E_note']='Single full-width row, original raster and coordinates retained; enlarged vector labels and highlights.'


def main():
    OUT.mkdir(exist_ok=True);split.OUT=OUT
    old.design.original.set_style();mpl.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none'})
    biology();sle_matrix();k_design();k_density();k_heatmap();k_matrices();k_stress()
    s=split.Page(800,850)
    s.place(ROOT/'scinfodesign/outputs/232_sle_panel_a_readability/Panel_AB.pdf',15,20,770,(690,190))
    s.letter(66,15,'A');s.letter(444,15,'B')
    s.place(OUT/'SLE_C.pdf',10,253,780,(780,215));s.letter(62,245,'C')
    s.place(OUT/'SLE_D.pdf',0,490,440,(440,350));s.letter(10,484,'D')
    s.place(OUT/'SLE_E.pdf',445,490,350,(350,350));s.letter(480,484,'E')
    s.save('Figure_3_SLE_balanced')
    k=split.Page(900,1050)
    k.place(OUT/'K562_A.pdf',10,25,270,(270,215));k.letter(75,20,'A')
    k.place(OUT/'K562_B.pdf',390,17,500,(335,177));k.letter(420,20,'B')
    k.place(OUT/'K562_C.pdf',450,290,440,(440,490));k.letter(460,284,'C')
    k.place(OUT/'K562_D.pdf',5,308,425,(425,445));k.letter(45,288,'D')
    ew,eh=AUDIT['K562_E_dimensions']
    k.place(OUT/'K562_E.pdf',10,799,880,(ew,eh),(0,15,ew,eh-15));k.letter(40,792,'E')
    k.save('Figure_4_K562_balanced')
    AUDIT.update(status='AWAITING_VISUAL_REVIEW',SLE_placements=s.records,K562_placements=k.records,statistics_recomputed=False)
    (OUT/'AUDIT.json').write_text(json.dumps(AUDIT,indent=2)+'\n')
    shutil.copy2(__file__,OUT/Path(__file__).name)

if __name__=='__main__':main()
