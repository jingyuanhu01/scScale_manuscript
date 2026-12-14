"""Split version 232 into standalone, vector SLE and K562 main figures."""
from pathlib import Path
import json, subprocess, shutil, hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import reflow_content_driven_compact_layout as native

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'scinfodesign/outputs/233_split_SLE_K562'
SOURCE=ROOT/'scinfodesign/outputs/232_sle_panel_a_readability'
PDF=SOURCE/'Figure_SLE_ABCDE_K562_FJ.pdf'

class Page:
    def __init__(self,w,h):
        self.w,self.h=w,h;self.records=[]
        self.tex=[r'\documentclass{article}',r'\usepackage{graphicx,xcolor,helvet}',
            rf'\usepackage[paperwidth={w}bp,paperheight={h}bp,margin=0bp]{{geometry}}',
            r'\pagestyle{empty}\setlength{\parindent}{0pt}\begin{document}\setlength{\unitlength}{1bp}',
            rf'\noindent\begin{{picture}}({w},{h})']
    def place(self,src,x,y,w,dim,crop=None):
        pw,ph=dim;opts=f'width={w}bp'
        if crop:
            cx,cy,cw,ch=crop;opts+=f',trim={cx}bp {ph-cy-ch}bp {pw-cx-cw}bp {cy}bp,clip'
        else:cw,ch=pw,ph
        h=w*ch/cw
        self.tex.append(r'\put('+f'{x},{self.h-y-h}'+r'){\includegraphics['+opts+r']{\detokenize{'+str(src)+'}}}')
        self.records.append(dict(source=str(src),x=x,top=y,width=w,height=h,crop=crop))
    def mask(self,x,y,w,h):
        self.tex.append(r'\put('+f'{x},{self.h-y-h}'+r'){\color{white}\rule{'+f'{w}bp'+'}{'+f'{h}bp'+'}}')
    def letter(self,x,y,t):
        self.tex.append(r'\put('+f'{x},{self.h-y}'+r'){\makebox(0,0)[lb]{\sffamily\bfseries\fontsize{11}{13}\selectfont '+t+'}}')
    def save(self,stem):
        (OUT/(stem+'.tex')).write_text('\n'.join(self.tex+[r'\end{picture}\end{document}'])+'\n')
        subprocess.run(['pdflatex','-interaction=batchmode','-halt-on-error',stem+'.tex'],cwd=OUT,check=True)
        subprocess.run(['pdftocairo','-png','-scale-to','2000','-singlefile',stem+'.pdf',stem],cwd=OUT,check=True)

def matrix():
    m=native.matrix
    source=pd.read_csv(m.SOURCE/'FIGURE_DISPLAY_SOURCE_ALL_REPEATS.csv')
    rows=pd.read_csv(m.SOURCE/'DISPLAY_ROWS_LOCK.csv').sort_values('display_row')
    rows=rows[rows.module!='Unassigned'].reset_index(drop=True)
    mapping=m.columns(pd.read_csv(m.SOURCE/'THRESHOLD_DESIGNS.csv'))
    fig,frame=m.draw(rows,source,mapping,0)
    fig.set_size_inches(370/72,660/72)
    meta,ax,cax=fig.axes
    meta.set_position([.01,.09,.33,.81]);ax.set_position([.36,.09,.625,.81])
    for t in meta.texts:t.set_fontsize(7.5 if t.get_text() in ['Gene','Cell type','Ancestry'] else 8.7)
    for t in ax.texts:
        t.set_fontsize(8.5)
        if t.get_text().startswith('Global ='):t.set_position((t.get_position()[0],1.09))
    for ln in ax.lines:
        if np.allclose(ln.get_ydata(),[1.087,1.087]):ln.set_ydata([1.05,1.05])
    ax.tick_params(axis='x',labelsize=6.5)
    fig.legends[0].set_bbox_to_anchor((.29,.04))
    cax.set_position([.72,.06,.25,.012]);cax.xaxis.label.set_fontsize(7.2)
    ref=pd.read_csv(ROOT/'scinfodesign/outputs/225_sle_abcd_reflow/PANEL_C_DISPLAY_SOURCE.csv')
    paired=frame.merge(ref,on=['reference_id','column'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(paired)==240
    for key in ['logFC','FDR','full_logFC','full_FDR']:
        np.testing.assert_allclose(paired[key+'_new'],paired[key+'_old'],equal_nan=True)
    np.testing.assert_array_equal(paired.retained_new,paired.retained_old)
    frame.to_csv(OUT/'SLE_D_DISPLAY_SOURCE.csv',index=False)
    fig.savefig(OUT/'SLE_D.pdf');plt.close(fig)

def heatmap():
    from matplotlib.colors import ListedColormap
    src=ROOT/'CASE3_MODULE_HEATMAP_LATEST_V9_PACKAGE/figures'
    frame=pd.read_csv(src/'BINARY_VALUES.csv')
    raw=pd.read_csv(src/'HEATMAP_VALUES.csv')
    keys=[f'budget_{b}' for b in range(10,100,10)]+['Full']
    values=frame[keys].to_numpy(int)
    np.testing.assert_array_equal(values,(raw[keys].to_numpy()/raw[['Full']].to_numpy()>=.9).astype(int))
    fig=plt.figure(figsize=(330/72,570/72))
    ax=fig.add_axes([.565,.025,.37,.95]);ref=fig.add_axes([.949,.025,.041,.95],sharey=ax)
    for current,v in [(ax,values[:,:9]),(ref,values[:,9:])]:
        current.imshow(v,cmap=ListedColormap(['white','#2b78b5']),vmin=0,vmax=1,aspect='auto',interpolation='nearest')
        n=v.shape[1]
        current.hlines(np.arange(-.5,52,1),-.5,n-.5,colors='#dbe1e6',linewidth=.4)
        current.vlines(np.arange(-.5,n,1),-.5,51.5,colors='#dbe1e6',linewidth=.4)
        current.tick_params(length=0,pad=3);current.xaxis.tick_top()
        for spine in current.spines.values():spine.set_visible(False)
    ax.set_xticks(range(9),[f'{b}%' for b in range(10,100,10)],fontsize=6,rotation=45,ha='left')
    ref.set_xticks([0],['Full'],fontsize=5.7)
    ax.set_yticks(range(52),frame.module,fontsize=6.1)
    ref.tick_params(axis='y',labelleft=False)
    fig.savefig(OUT/'K562_C.pdf');plt.close(fig)
    frame.to_csv(OUT/'K562_C_BINARY_SOURCE.csv',index=False)

def main():
    OUT.mkdir(exist_ok=True)
    native.OUT=OUT;native.make_bd();matrix();heatmap()
    # Native violin axes replace the older wide source crop, without reanalysis.
    sle=Page(1000,715)
    sle.place(SOURCE/'Panel_AB.pdf',10,25,600,(690,190))
    sle.letter(58,17,'A');sle.letter(344,17,'B')
    sle.place(OUT/'Panel_B.pdf',10,210,590,(540,280));sle.letter(62,205,'C')
    sle.place(OUT/'SLE_D.pdf',620,25,370,(370,660));sle.letter(624,17,'D')
    # Retain original one-row ancestry association layout and both column headings.
    sle.place(PDF,0,538,600,(1224,1290),(0,525,714,175))
    sle.mask(62,538,15,16);sle.letter(67,551,'E')
    sle.save('Figure_3_SLE')
    # Independent K562 panels, preserving vector aspect ratios and source coordinates.
    k=Page(1120,625)
    k.place(PDF,0,18,310,(1224,1290),(20,710,310,155))
    k.place(PDF,310,18,470,(1224,1290),(340,710,470,160))
    k.place(PDF,0,196,790,(1224,1290),(20,865,790,205))
    k.place(PDF,0,421,790,(1224,1290),(20,1075,790,200))
    k.place(OUT/'K562_C.pdf',790,38,330,(330,570))
    # Remove only former F-J letter glyphs, not data or budget headings.
    for x,y,w,h,tx,ty,letter in [(55,18,17,19,60,33,'A'),(325,18,18,19,330,33,'B'),
            (55,196,18,18,60,212,'D'),(55,421,18,21,60,440,'E'),
            (801,18,20,19,806,33,'C')]:
        k.mask(x,y,w,h);k.letter(tx,ty,letter)
    k.save('Figure_4_K562')
    (OUT/'LAYOUT_AUDIT.json').write_text(json.dumps({'status':'AWAITING_VISUAL_REVIEW',
      'source':str(PDF),'source_sha256':hashlib.sha256(PDF.read_bytes()).hexdigest(),
      'SLE':sle.records,'K562':k.records,'K562_letter_map':dict(zip('FGHIJ','ABCDE')),
      'SLE_D_verified_points':240,'statistics_recomputed':False,
      'SLE_C_E_note':'Violin geometry rerendered from unchanged original donor data; E remains vector source.',
      'page_sizes_bp':{'SLE':[1000,715],'K562':[1120,625]}},indent=2)+'\n')
    shutil.copy2(__file__,OUT/Path(__file__).name)

if __name__=='__main__':main()
