#!/usr/bin/env python3
"""Layout-only replacement: one Full column and nine threshold columns."""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.patheffects as path_effects

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'outputs/203_sle_edger_detection_retention'
OUT=ROOT/'outputs/204_sle_edger_compact_matrix'
FULL='C_FULL_CELLS_FULL_RNA'
MODULES=['Up-Pan','Up-Monocyte','Up-T','Up-B','Down-Pan','Down-Monocyte','Unassigned']
COLORS={'Up-Pan':'#4867AA','Up-Monocyte':'#E07B39','Up-T':'#55A868','Up-B':'#B279A2',
        'Down-Pan':'#6B7785','Down-Monocyte':'#D4A72C','Unassigned':'#999999'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'})

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(1024*1024): h.update(chunk)
    return h.hexdigest()

def rows_layout(display):
    ys=[];headers=[];labels=[];ids=[];y=0.
    for module in MODULES:
        group=display[display.module.eq(module)]
        if group.empty:continue
        headers.append((y,module));y+=1.05
        for r in group.itertuples(index=False):
            ys.append(y);ids.append(int(r.reference_id))
            labels.append(f'{r.gene} · {r.cell_type} · {"AS" if r.ancestry=="Asian" else "EU"}')
            y+=1.
        y+=.35
    assert ids==display.reference_id.tolist()
    return np.array(ys),headers,labels,ids,y

def columns(designs):
    result=[{'column':0,'x':0.,'label':'Full','dataset_id':FULL,'tau_G':np.nan,'tau_L':np.nan}]
    for group,g in enumerate([.30,.50,.75]):
        for j,l in enumerate([.20,.40,.60]):
            row=designs[np.isclose(designs.tau_G,g)&np.isclose(designs.tau_L,l)].iloc[0]
            result.append({'column':len(result),'x':1.45+2.65*group+.75*j,'label':f'{l:.2f}',
                           'dataset_id':row.dataset_id,'tau_G':g,'tau_L':l})
    return pd.DataFrame(result)

def draw(display,source,mapping,rep,title=None):
    fig=plt.figure(figsize=(7.8,6.1))
    ax=fig.add_axes([.30,.16,.675,.715])
    ys,headers,labels,ids,height=rows_layout(display)
    norm=Normalize(-3,3);cmap=plt.get_cmap('RdBu_r');frames=[]
    ax.axvspan(-.40,.40,color='#f1f4f7',zorder=0)
    for c in mapping.itertuples(index=False):
        subset=source[source.dataset_id.eq(c.dataset_id)&source['repeat'].eq(0 if c.dataset_id==FULL else rep)]
        assert len(subset)==len(ids) and subset.reference_id.is_unique
        frame=subset.set_index('reference_id').loc[ids].copy()
        expected=frame.estimable & frame.FDR.lt(.05) & frame.logFC.abs().gt(.5) & (np.sign(frame.logFC)==np.sign(frame.full_logFC))
        np.testing.assert_array_equal(frame.retained,expected)
        frame['figure_repeat']=rep;frame['column']=c.column;frame['x']=c.x;frame['y']=ys
        frame['tau_G']=c.tau_G;frame['tau_L']=c.tau_L;frames.append(frame.reset_index())
        for kind,mask in [('retained',frame.retained.to_numpy(bool)),
                          ('not_retained',(frame.estimable&~frame.retained).to_numpy(bool)),
                          ('not_estimable',(~frame.estimable).to_numpy(bool))]:
            if not mask.any():continue
            xs=np.full(mask.sum(),c.x)
            color=cmap(norm(frame.loc[mask,'logFC']))
            if kind=='not_estimable':
                ax.scatter(xs,ys[mask],s=20,marker='x',color='#737e89',linewidths=.8,zorder=3)
            else:
                pts=ax.scatter(xs,ys[mask],s=24,facecolors=color if kind=='retained' else 'none',
                               edgecolors='#74808c' if kind=='retained' else color,
                               linewidths=.35 if kind=='retained' else .8,zorder=3)
                if kind=='not_retained':
                    pts.set_path_effects([path_effects.Stroke(linewidth=1.25,foreground='#85909b'),path_effects.Normal()])
    ax.set_xlim(-.48,8.68);ax.set_ylim(height-.5,-.6)
    ax.set_yticks(ys,labels,fontsize=7.3);ax.tick_params(axis='y',length=0,pad=6)
    ax.set_xticks(mapping.x,mapping.label,fontsize=8)
    ax.tick_params(axis='x',top=True,bottom=False,labeltop=True,labelbottom=False,length=0,pad=6)
    for y,module in headers:
        ax.axhline(y-.25,color='#dce2e8',lw=.6,zorder=1)
        ax.text(-.59,y,module.replace('Monocyte','Mono.'),ha='right',va='center',fontsize=7.8,
                fontweight='bold',color=COLORS[module],clip_on=False)
    for x in [.82,3.50,6.15]:ax.axvline(x,color='#dce2e8',lw=.65,zorder=1)
    trans=ax.get_xaxis_transform()
    ax.text(.77,1.031,'Local',transform=trans,ha='center',va='center',fontsize=7.4,color='#596573',clip_on=False)
    for g in [.30,.50,.75]:
        part=mapping[np.isclose(mapping.tau_G,g)]
        ax.text(part.x.mean(),1.10,f'Global = {g:.2f}',transform=trans,ha='center',va='center',
                fontsize=9,fontweight='bold',clip_on=False)
        ax.plot([part.x.min()-.28,part.x.max()+.28],[1.059,1.059],transform=trans,color='#b3bcc7',lw=.8,clip_on=False)
    ax.text(-.59,-2.08,'Gene · cell type · ancestry',ha='right',va='center',fontsize=7.2,color='#596573',clip_on=False)
    for spine in ax.spines.values():spine.set_visible(False)
    legend=[Line2D([],[],marker='o',linestyle='none',markersize=4.7,markerfacecolor='#555',markeredgecolor='#555',label='Retained'),
            Line2D([],[],marker='o',linestyle='none',markersize=4.7,markerfacecolor='none',markeredgecolor='#555',label='Not retained')]
    if any((~f.estimable).any() for f in frames):
        legend.append(Line2D([],[],marker='x',linestyle='none',color='#737e89',label='Not estimable'))
    fig.legend(handles=legend,loc='center left',bbox_to_anchor=(.295,.080),frameon=False,ncol=len(legend),fontsize=7.7,
               handletextpad=.5,columnspacing=1.4)
    cax=fig.add_axes([.71,.079,.245,.017])
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',extend='both')
    cb.set_ticks([-3,0,3]);cb.ax.tick_params(labelsize=7,length=2,pad=2)
    cb.set_label('Disease effect (log₂FC)',fontsize=7.5,labelpad=2)
    if title:fig.suptitle(title,fontsize=9,y=.993)
    return fig,pd.concat(frames,ignore_index=True)

def main(out):
    if out.exists():
        audit_path=out/'FIGURE_AUDIT.json'
        if not audit_path.exists() or json.loads(audit_path.read_text())['status']!='PASS_DATA_AUDIT_AWAITING_VISUAL_REVIEW':
            raise FileExistsError('Use a new output directory; do not overwrite finished figures')
        draft=out/'LAYOUT_FIRST_PREVIEW.png'
        if not draft.exists():shutil.copy2(out/'Figure_SLE_DE_retention_compact_preview.png',draft)
    assert json.loads((SOURCE/'ANALYSIS_STATUS.json').read_text())['status']=='COMPLETE'
    names=['FIGURE_DISPLAY_SOURCE_ALL_REPEATS.csv','DISPLAY_ROWS_LOCK.csv','THRESHOLD_DESIGNS.csv',
           'REFERENCE_AND_DISPLAY_LOCK.json','THRESHOLD_RETENTION_SUMMARY.csv','CHECKSUMS.sha256']
    hashes={n:digest(SOURCE/n) for n in names}
    source=pd.read_csv(SOURCE/names[0]);display=pd.read_csv(SOURCE/names[1]).sort_values('display_row').reset_index(drop=True)
    designs=pd.read_csv(SOURCE/names[2]);mapping=columns(designs)
    assert len(display)==27 and len(mapping)==10
    out.mkdir(parents=True,exist_ok=True)
    mapping.to_csv(out/'COLUMN_MAPPING.csv',index=False)
    saved=[]
    for rep in range(3):
        fig,frame=draw(display,source,mapping,rep)
        saved.append(frame)
        if rep==0:
            for ext in ['png','pdf','svg']:
                fig.savefig(out/f'Figure_SLE_DE_retention_compact.{ext}',dpi=360,facecolor='white')
            fig.savefig(out/'Figure_SLE_DE_retention_compact_preview.png',dpi=150,facecolor='white')
        plt.close(fig)
    with PdfPages(out/'Figure_SLE_DE_retention_compact_all_repeats.pdf') as pdf:
        for rep in range(3):
            fig,_=draw(display,source,mapping,rep,title=f'Sampling repeat {rep+1}')
            pdf.savefig(fig,facecolor='white');plt.close(fig)
    all_source=pd.concat(saved,ignore_index=True)
    assert len(all_source)==810 and not all_source.duplicated(['reference_id','column','figure_repeat']).any()
    all_source.to_csv(out/'FIGURE_SOURCE_ALL_REPEATS.csv',index=False)
    for n in names:
        assert digest(SOURCE/n)==hashes[n]
    shutil.copy2(SOURCE/'DISPLAY_ROWS_LOCK.csv',out/'DISPLAY_ROWS_LOCK.csv')
    shutil.copy2(Path(__file__),out/Path(__file__).name)
    report={'status':'PASS_DATA_AUDIT_AWAITING_VISUAL_REVIEW','change':'layout only; 9 panels merged into one 27-row x 10-column matrix',
            'Full_reference_shown_once':True,'all_nine_threshold_combinations_shown':True,
            'same_27_prelocked_rows':True,'same_repeat0_main':True,'all_three_repeats_available':True,
            'no_statistical_refit_or_reselection':True,'old_files_unchanged':True,'figure_size_inches':[7.8,6.1],
            'old_figure_size_inches':[11.2,15.5],'source_sha256':hashes,'color_limits':[-3,3],
            'Full_discovery_denominator_for_original_metrics':502,'display_rows_not_metric_denominator':True}
    (out/'FIGURE_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'README_合并图.md').write_text('''# 合并后的疾病发现保留图

仅调整原 203 输出的排版，没有重算或挑选基因。

- 每一行是一项固定的“基因 × 细胞类型 × 人群”的疾病发现。
- 左侧 Full 列只显示一次；右侧九列保留全部阈值组合。上层分组是 Global，第二层数字是 Local。
- 实心点：在统一差异表达标准下再次检出，方向与 Full 一致。空心点：有估计值，但没有满足全部保留条件，不代表生物学变化不存在。
- 红／蓝表示 SLE 相对健康对照表达升高／降低，深浅表示 log2FC 幅度，沿用原来的共同色标。
- Up-Pan、Up-B 等是原论文对基因的分组；具体效应对应行中写明的细胞类型，不保证与模块名称同方向。
- AS=Asian，EU=European American。T4/T8、cM/ncM 等沿用原作者细胞类型标签。

主图仍是预先锁定的 27 项和第一次重复；完整三次重复另存 PDF。统计评价的分母仍是 203 输出中的 502 项 Full 发现，不是图上这 27 项。
部分列相同是因为不同阈值选出了同一个实际设计。

读图例子：GBP1 · T4 · EU 在 Full 为实心，在 G=0.30/L=0.20 为空心，在 G=0.75/L=0.60 又为实心：相同的疾病发现在最低阈值设计下未达到检出标准，在最高阈值设计下得到保留。无需在九个小图之间寻找同一行。

图片为 7.8 × 6.1 英寸（约 198 × 155 毫米），比原 11.2 × 15.5 英寸版面紧凑。PDF/SVG 可按论文版式继续等比例缩放。
''')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--outdir',type=Path,default=OUT);a=p.parse_args();main(a.outdir)
