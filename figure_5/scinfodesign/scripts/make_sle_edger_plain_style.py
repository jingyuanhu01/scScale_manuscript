#!/usr/bin/env python3
"""Readability-only revision with explicit metadata columns and Local headers."""
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from make_sle_edger_compact_matrix import SOURCE, ROOT, FULL, COLORS, digest, rows_layout, columns

OUT=ROOT/'outputs/209_sle_edger_plain_style'

def draw(display,source,mapping,rep,title=None):
    fig=plt.figure(figsize=(7.5,5.5))
    meta=fig.add_axes([.017,.125,.29,.73])
    ax=fig.add_axes([.315,.125,.67,.73],sharey=meta)
    ys,headers,_,ids,height=rows_layout(display)
    meta.set_xlim(0,1);ax.set_xlim(-.48,8.68)
    ax.set_ylim(height-.5,-.6)
    norm=Normalize(-3,3);cmap=plt.get_cmap('RdBu_r');frames=[]
    for c in mapping.itertuples(index=False):
        frame=source[source.dataset_id.eq(c.dataset_id)&source['repeat'].eq(0 if c.dataset_id==FULL else rep)].set_index('reference_id').loc[ids].copy()
        assert len(frame)==24 and frame.index.is_unique
        expected=frame.estimable & frame.FDR.lt(.05) & frame.logFC.abs().gt(.5) & (np.sign(frame.logFC)==np.sign(frame.full_logFC))
        np.testing.assert_array_equal(frame.retained,expected)
        frame['figure_repeat']=rep;frame['column']=c.column;frame['x']=c.x;frame['y']=ys
        frame['tau_G']=c.tau_G;frame['tau_L']=c.tau_L;frames.append(frame.reset_index())
        kept=frame.retained.to_numpy(bool)
        lost=(frame.estimable&~frame.retained).to_numpy(bool)
        missing=(~frame.estimable).to_numpy(bool)
        if kept.any():
            ax.scatter(np.full(kept.sum(),c.x),ys[kept],s=52,c=cmap(norm(frame.loc[kept,'logFC'])),
                       edgecolors='#444444',linewidths=.7,zorder=3)
        if lost.any():
            ax.scatter(np.full(lost.sum(),c.x),ys[lost],s=52,facecolors='white',
                       edgecolors='#444444',linewidths=.7,zorder=3)
        if missing.any():
            ax.scatter(np.full(missing.sum(),c.x),ys[missing],s=38,marker='x',c='#444444',linewidths=.7,zorder=3)
    # Numerically verify that both axes map every row to the same display height.
    fig.canvas.draw()
    np.testing.assert_allclose(
        meta.transData.transform(np.column_stack([np.zeros(len(ys)),ys]))[:,1],
        ax.transData.transform(np.column_stack([np.zeros(len(ys)),ys]))[:,1],
        atol=1e-9)
    # The three metadata headers share exactly the same x coordinates as their values.
    positions=[.015,.51,.84]
    for y,r in zip(ys,display.itertuples(index=False)):
        meta.text(positions[0],y,r.gene,ha='left',va='center',fontsize=7.8,color='#18222e')
        meta.text(positions[1],y,r.cell_type,ha='center',va='center',fontsize=7.8,color='#18222e')
        meta.text(positions[2],y,'Asian' if r.ancestry=='Asian' else 'European',ha='center',va='center',fontsize=7.5,color='#18222e')
    for x,label,align in zip(positions,['Gene','Cell type','Ancestry'],['left','center','center']):
        meta.text(x,1.04,label,transform=meta.get_xaxis_transform(),ha=align,va='center',fontsize=7.8,fontweight='normal',clip_on=False)
    for y,module in headers:
        meta.text(positions[0],y,module.replace('Monocyte','Mono.'),ha='left',va='center',fontsize=7.8,fontweight='normal',color='#222222')
    ax.axvline(.82,color='#bbbbbb',lw=.45,zorder=0)
    ax.set_xticks(mapping.x,['Full' if i==0 else f'Local\n{v:.2f}' for i,v in enumerate(mapping.tau_L)],fontsize=7.7)
    ax.tick_params(axis='x',top=True,bottom=False,labeltop=True,labelbottom=False,length=0,pad=6)
    for label in ax.get_xticklabels():label.set_linespacing(1.2)
    trans=ax.get_xaxis_transform()
    for g in [.30,.50,.75]:
        part=mapping[np.isclose(mapping.tau_G,g)]
        ax.text(part.x.mean(),1.13,f'Global = {g:.2f}',transform=trans,ha='center',va='center',fontsize=8,fontweight='normal',clip_on=False)
        ax.plot([part.x.min()-.32,part.x.max()+.32],[1.087,1.087],transform=trans,color='#777777',lw=.45,clip_on=False)
    for panel in [meta,ax]:
        panel.set_yticks([])
        for spine in panel.spines.values():spine.set_visible(False)
    meta.set_xticks([])
    handles=[Line2D([],[],marker='o',linestyle='none',markersize=7.0,markerfacecolor='#777777',markeredgecolor='#444444',markeredgewidth=.7,label='Retained'),
             Line2D([],[],marker='o',linestyle='none',markersize=7.0,markerfacecolor='white',markeredgecolor='#444444',markeredgewidth=.7,label='Not retained')]
    if any((~f.estimable).any() for f in frames):handles.append(Line2D([],[],marker='x',linestyle='none',color='#444444',label='Not estimable'))
    fig.legend(handles=handles,loc='center left',bbox_to_anchor=(.32,.045),frameon=False,ncol=len(handles),fontsize=8,
               handletextpad=.6,columnspacing=1.4)
    cax=fig.add_axes([.735,.052,.23,.017])
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',extend='neither')
    cb.outline.set_linewidth(.4)
    cb.set_ticks([-3,0,3]);cb.ax.tick_params(labelsize=7.3,length=2,pad=2)
    cb.set_label('Retained effect (log₂FC)',fontsize=7.7,labelpad=2)
    if title:fig.suptitle(title,fontsize=9,y=.995)
    return fig,pd.concat(frames,ignore_index=True)

def main():
    if OUT.exists():raise FileExistsError('New outputs only')
    paths=[SOURCE/'FIGURE_DISPLAY_SOURCE_ALL_REPEATS.csv',SOURCE/'DISPLAY_ROWS_LOCK.csv',SOURCE/'THRESHOLD_DESIGNS.csv',
           ROOT/'outputs/204_sle_edger_compact_matrix/FIGURE_AUDIT.json']
    hashes={str(p):digest(p) for p in paths}
    source=pd.read_csv(paths[0]);display=pd.read_csv(paths[1]).sort_values('display_row').reset_index(drop=True)
    display=display.loc[~display.module.eq('Unassigned')].reset_index(drop=True)
    assert len(display)==24
    mapping=columns(pd.read_csv(paths[2]));OUT.mkdir(parents=True)
    sources=[]
    with PdfPages(OUT/'Figure_SLE_DE_retention_plain_all_repeats.pdf') as pdf:
        for rep in range(3):
            fig,frame=draw(display,source,mapping,rep)
            sources.append(frame)
            if rep==0:
                for ext in ['png','pdf','svg']:fig.savefig(OUT/f'Figure_SLE_DE_retention_plain.{ext}',dpi=400,facecolor='white')
                fig.savefig(OUT/'Figure_SLE_DE_retention_plain_preview.png',dpi=160,facecolor='white')
            pdf.savefig(fig,facecolor='white');plt.close(fig)
    result=pd.concat(sources,ignore_index=True)
    check=result.merge(source,on=['reference_id','dataset_id','repeat'],suffixes=('_new','_old'),validate='many_to_one')
    assert len(check)==720
    for name in ['logFC','FDR','full_logFC','full_FDR']:
        np.testing.assert_allclose(check[name+'_new'],check[name+'_old'],atol=1e-12,rtol=1e-12,equal_nan=True)
    np.testing.assert_array_equal(check.retained_new,check.retained_old)
    result.to_csv(OUT/'FIGURE_SOURCE_ALL_REPEATS.csv',index=False)
    mapping.to_csv(OUT/'COLUMN_MAPPING.csv',index=False)
    for p in paths:assert digest(p)==hashes[str(p)]
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    audit={'status':'PASS_DATA_AUDIT_AWAITING_VISUAL_REVIEW','source_sha256':hashes,'verified_points':720,
           'same_prelocked_rows':24,'display_only_removed_module':'Unassigned','main_repeat':0,'all_nine_thresholds_preserved':True,'no_statistical_changes':True,
           'metadata_headers_aligned_to_separate_columns':True,'row_alignment_verified_in_display_coordinates':True,'metadata_width_fraction':.29,'matrix_left_fraction':.315,'local_label_repeated_above_each_threshold':True,
           'marker_area_old':52,'marker_area_new':52,'new_encoding':'retained: colored fill with dark outline; non-retained: white fill and single dark outline; color no longer encodes effects on non-retained dots',
           'effect_color_limits_unchanged':[-3,3],'figure_size_inches':[7.5,5.5]}
    (OUT/'FIGURE_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    (OUT/'README_紧凑六分组版.md').write_text('''# 疾病发现保留图：紧凑六分组版

按用户要求仅从展示中去掉 Unassigned 的三行，保留其余 24 行原先锁定的发现及顺序。原始 502 项统计总体、效应、FDR、判定规则、九组阈值与三次重复均不变；旧版图和原数据未删除。

左侧注释区宽度由画布的 34% 减至 29%，Cell type 和 Ancestry 向基因列靠拢，矩阵同步左移；逐行验证文字和点使用完全一致的显示纵坐标。图幅为 7.5 × 5.5 英寸，收紧顶部与底部留白；分组标题统一使用黑灰色常规字重，去除各分组横线、注释列竖线和 Full 背景，仅保留 Full 与阈值列间的细线。仍使用彩色实心表示保留、深灰空心表示未保留，颜色仅显示保留项的 log2FC。独立的 Gene、Cell type、Ancestry 列及每列 Local 标签保持不变。

导出 400 dpi PNG、矢量 PDF/SVG 和全部三次重复 PDF。主图为 repeat 0。展示数据包含 24 × 10 × 3 = 720 个点，逐项核验效应、FDR 与保留状态和原始结果一致。此版本不是重新筛选显著基因或重新计算统计。
''')
    print(json.dumps(audit,indent=2),flush=True)

if __name__=='__main__':main()
