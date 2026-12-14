"""Layout-only: SLE A/B/D left, tall C right; K562 letters E-I."""
from pathlib import Path
import hashlib, json, shutil, subprocess
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import make_sle_minimum_budget_publication_figure as design
import make_sle_edger_plain_style as matrix

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'scinfodesign/outputs/228_content_driven_compact_layout'
BASE=ROOT/'scinfodesign/outputs/199_two_case_D_title/Figure_Case1_SLE_Case2_K562_final.pdf'
PREV=ROOT/'scinfodesign/outputs/224_two_case_minimum_budget_labels/Figure_SLE_K562_simplified_A.pdf'
PLAN=ROOT/'scinfodesign/outputs/185_sle_retrospective_256_rebuild/planning'
H=1235

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def make_a():
    design.STEP5=design.PLANNING=PLAN
    design.original.set_style()
    mpl.rcParams.update({'font.size':8.5,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,
                         'axes.linewidth':.65,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(450/72,210/72));ax=fig.add_axes([56/450,32/210,376/450,168/210])
    design.draw_reads_landscape(ax);ax.set_title('',loc='left');ax.set_title('')
    extra,region,g,l,star=list(ax.collections);extra.remove()
    for p in list(ax.patches):p.remove()
    ax.get_legend().remove();region.set_alpha(.22);g.set_linewidth(1.55);l.set_linewidth(1.75)
    line=ax.lines[0];line.set_linewidth(1.3);line.set_dashes([4,3])
    star.set_sizes([120]);star.set_linewidths([.8])
    ax.grid(False);ax.set_xlim(0,5000);ax.set_ylim(500,15000)
    ax.set_xticks([0,2500,5000]);ax.set_yticks([500,5000,10000,15000]);ax.tick_params(length=3,width=.65,pad=3)
    ax.set_xlabel('Cells per donor',labelpad=4);ax.set_ylabel('Raw GEX read pairs per cell',labelpad=5)
    sx,sy=map(float,star.get_offsets()[0])
    ax.annotate('Minimum\nbudget',xy=(850,sx*sy/850),xytext=(60,6500),fontsize=8,color=design.GREEN,
        arrowprops={'arrowstyle':'-','color':design.GREEN,'lw':.65},ha='left')
    ax.text(3400,2720,'Local ≥ 0.60',color=design.GZMH,fontsize=9)
    ax.text(240,2750,'Global ≥ 0.75',color='#6C4AA0',fontsize=9,va='bottom')
    ax.text(3500,12200,'Feasible region',fontsize=8.5,color='#73857B',ha='center')
    ax.annotate('Minimum-budget design',xy=(sx,sy),xytext=(8,7),textcoords='offset points',fontsize=8.4,
                color=design.INK,ha='left',va='bottom')
    fig.savefig(OUT/'Panel_A.pdf');fig.savefig(OUT/'Panel_A.png',dpi=160);plt.close(fig)

def make_c():
    source=pd.read_csv(matrix.SOURCE/'FIGURE_DISPLAY_SOURCE_ALL_REPEATS.csv')
    display=pd.read_csv(matrix.SOURCE/'DISPLAY_ROWS_LOCK.csv').sort_values('display_row')
    display=display[display.module!='Unassigned'].reset_index(drop=True)
    mapping=matrix.columns(pd.read_csv(matrix.SOURCE/'THRESHOLD_DESIGNS.csv'))
    fig,frame=matrix.draw(display,source,mapping,0)
    fig.set_size_inches(540/72,350/72,forward=True)
    meta,ax,cax=fig.axes
    meta.set_position([.017,.125,.29,.73]);ax.set_position([.315,.125,.67,.73])
    for t in meta.texts:
        if t.get_text() in ['Gene','Cell type','Ancestry']:
            t.set_position((t.get_position()[0],1.04))
    for t in ax.texts:
        if t.get_text().startswith('Global ='):t.set_position((t.get_position()[0],1.13))
    for ln in ax.lines:
        if np.allclose(ln.get_ydata(),[1.087,1.087]):ln.set_ydata([1.087,1.087])
    fig.legends[0].set_bbox_to_anchor((.32,.045))
    cax.set_position([.735,.075,.23,.017])
    # Reflow the canvas and axes, not a raster or the circular markers.
    fig.canvas.draw()
    ys=frame[frame.column==frame.column.iloc[0]].y.to_numpy()
    np.testing.assert_allclose(meta.transData.transform(np.c_[np.zeros(len(ys)),ys])[:,1],
                               ax.transData.transform(np.c_[np.zeros(len(ys)),ys])[:,1],atol=1e-8)
    previous=pd.read_csv(ROOT/'scinfodesign/outputs/209_sle_edger_plain_style/FIGURE_SOURCE_ALL_REPEATS.csv')
    previous=previous[previous.figure_repeat==0]
    merged=frame.merge(previous,on=['reference_id','column'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(merged)==240
    for name in ['logFC','FDR','full_logFC','full_FDR']:
        np.testing.assert_allclose(merged[name+'_new'],merged[name+'_old'],equal_nan=True,atol=1e-12,rtol=1e-12)
    np.testing.assert_array_equal(merged.retained_new,merged.retained_old)
    frame.to_csv(OUT/'PANEL_C_DISPLAY_SOURCE.csv',index=False)
    fig.savefig(OUT/'Panel_C.pdf');fig.savefig(OUT/'Panel_C.png',dpi=180);plt.close(fig)


def make_bd():
    bio=design.original
    bio.STEP9=PLAN.parent/'evaluation'
    summaries=[]
    for panel in ['B','D']:
        fw,fh=(540,280) if panel=='B' else (540,215)
        fig=plt.figure(figsize=(fw/72,fh/72))
        spec=fig.add_gridspec(1,1)[0]
        axes=bio.draw_biology_reproduction(fig,spec)
        chosen=axes[:4] if panel=='B' else [axes[4],axes[6],axes[5],axes[7]]
        def coordinate_digest():
            parts=[]
            for ax in chosen:
                for ln in ax.lines:parts.append(np.asarray(ln.get_xydata()).tobytes())
                for col in ax.collections:
                    parts.append(np.asarray(col.get_offsets()).tobytes())
                    parts.extend(p.vertices.tobytes() for p in col.get_paths())
            return hashlib.sha256(b''.join(parts)).hexdigest()
        before=coordinate_digest()
        for ax in list(fig.axes):
            if ax not in chosen:fig.delaxes(ax)
        rects=([(56,167,210,86),(306,167,210,86),(56,32,210,86),(306,32,210,86)]
               if panel=='B' else [(70,125,185,68),(325,125,185,68),(70,25,185,68),(325,25,185,68)])
        for ax,(x,y,w,h) in zip(chosen,rects):
            ax.set_position([x/fw,y/fh,w/fw,h/fh])
            ax.tick_params(labelsize=7.5)
            ax.xaxis.label.set_fontsize(8.5);ax.yaxis.label.set_fontsize(8.5)
        if panel=='B':
            for i,ax in enumerate(chosen):ax.set_yticks([0,20,40,60] if i<2 else [-2,-1,0,1,2])
        chosen[0].set_title('Full data',fontsize=10,pad=5,color=bio.FULL)
        chosen[1].set_title('Optimal design',fontsize=10,pad=5,color=bio.GLOBAL)
        if panel=='D':
            chosen[2].yaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
            chosen[2].set_ylabel('Naive CD4 T (%)',fontsize=8.5)
            for ax in chosen:
                for t in ax.texts:
                    if t.get_text()=='CROSS-CELL\nASSOCIATION':
                        t.set_position((-.33,.5));t.set_fontsize(7.5)
        after=coordinate_digest();assert before==after
        summaries.append({'panel':panel,'coordinates_before':before,'coordinates_after':after,
                          'dimensions_bp':[fw,fh],'axes_rectangles_bp':rects})
        fig.savefig(OUT/f'Panel_{panel}.pdf')
        fig.savefig(OUT/f'Panel_{panel}.png',dpi=180)
        plt.close(fig)
    (OUT/'BD_COORDINATE_AUDIT.json').write_text(json.dumps(summaries,indent=2)+'\n')

def compose():
    tex=[r'\documentclass{article}',r'\usepackage{graphicx,xcolor,helvet}',
        rf'\usepackage[paperwidth=1224bp,paperheight={H}bp,margin=0bp]{{geometry}}',
        r'\pagestyle{empty}\setlength{\parindent}{0pt}',r'\begin{document}\setlength{\unitlength}{1bp}',
        rf'\noindent\begin{{picture}}(1224,{H})']
    placements=[]
    def place(src,x,y,w,dim=(1224,1116),crop=None):
        pw,ph=dim;opts=f'width={w}bp'
        if crop:
            cx,cy,cw,ch=crop;opts+=f',trim={cx}bp {ph-cy-ch}bp {pw-cx-cw}bp {cy}bp,clip'
        else:cw,ch=pw,ph
        h=w*ch/cw
        tex.append(r'\put('+f'{x},{H-y-h}'+r'){\includegraphics['+opts+r']{\detokenize{'+str(src)+'}}}')
        placements.append({'source':str(src),'x':x,'top':y,'width':w,'height':h,'crop':crop})
    def label(x,y,text,size=11,bold=True,color=None,center=False):
        weight=r'\bfseries' if bold else '';col=rf'\color[HTML]{{{color}}}' if color else ''
        anchor='b' if center else 'lb'
        tex.append(r'\put('+f'{x},{H-y}'+r'){\makebox(0,0)['+anchor+r']{\sffamily'+weight+col+rf'\fontsize{{{size}}}{{{size+2}}}\selectfont '+text+'}}')
    def mask(x,y,w,h):tex.append(r'\put('+f'{x},{H-y-h}'+r'){\color{white}\rule{'+f'{w}bp'+'}{'+f'{h}bp'+'}}')
    label(80,22,'A');place(OUT/'Panel_A.pdf',24,35,450,(450,210))
    label(80,252,'B');place(OUT/'Panel_B.pdf',24,265,540,(540,280))
    label(650,22,'C');place(OUT/'Panel_C.pdf',640,35,540,(540,350))
    label(650,397,'D');place(OUT/'Panel_D.pdf',640,410,540,(540,215))
    # Content-driven placements; existing E-I lettering is inside each vector crop.
    ksource=ROOT/'scinfodesign/outputs/227_sle_balanced_panel_sizes/Figure_SLE_ABCD_K562_EI.pdf'
    place(ksource,20,550,310,(1224,1295),crop=(20,715,310,155))  # E
    place(ksource,340,635,470,(1224,1295),crop=(340,715,470,160))  # F
    place(ksource,810,635,414,(1224,1295),crop=(810,715,414,561))  # G
    place(ksource,20,800,790,(1224,1295),crop=(20,870,790,210))  # H
    place(ksource,20,1015,790,(1224,1295),crop=(20,1080,790,200))  # I
    tex.append(r'\end{picture}\end{document}')
    stem='Figure_SLE_ABCD_K562_EI'
    (OUT/(stem+'.tex')).write_text('\n'.join(tex)+'\n')
    subprocess.run(['pdflatex','-interaction=batchmode','-halt-on-error',stem+'.tex'],cwd=OUT,check=True)
    subprocess.run(['pdftocairo','-png','-scale-to','1900','-singlefile',stem+'.pdf',stem],cwd=OUT,check=True)
    subprocess.run(['pdftocairo','-svg',stem+'.pdf',stem+'.svg'],cwd=OUT,check=True)
    return placements

def main():
    if OUT.exists() and (OUT/'LAYOUT_AUDIT.json').exists() and json.loads((OUT/'LAYOUT_AUDIT.json').read_text())['status']=='COMPLETE':
        raise FileExistsError('Preserve completed layout')
    OUT.mkdir(exist_ok=True);make_a();make_c();make_bd();placements=compose()
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    (OUT/'LAYOUT_AUDIT.json').write_text(json.dumps({'status':'AWAITING_VISUAL_REVIEW','placements':placements,
        'page_size_bp':[1224,H],'no_new_statistics':True,'panel_C_verified_points':240,'panel_C_same_24_rows_and_9_thresholds':True,
        'B':'native 2x2 violin axes, 210bp x 86bp per plot; shorter x axes and preserved coordinates',
        'D':'2x2 axes under C; columns Full/Optimal, rows Pan-IFN/Monocyte IFN; coordinates unchanged',
        'panel_letters':{'SLE':['A','B','C','D'],'K562':['E','F','G','H','I']},
        'source_sha256':{str(p):sha(p) for p in [BASE,PREV,PLAN/'READS_AWARE_OPTIMUM.json',
            matrix.SOURCE/'FIGURE_DISPLAY_SOURCE_ALL_REPEATS.csv']}},indent=2)+'\n')
    (OUT/'README_布局说明.md').write_text('按内容紧凑排版：AB 左列、CD 右列，但不强求底部对齐。A450×210bp保持紧凑；B恢复为540×280bp，未拉长横轴；C540×350bp；D540×215bp。K562的E、F、G、H、I从已确认的227总图独立裁切，以原比例矢量接排，E从550bp开始，F/G从635bp开始，没有共同case分界线。总页高由1295bp缩至1235bp。数据、阈值、字母顺序与统计结果保持不变。\n')

if __name__=='__main__':main()
