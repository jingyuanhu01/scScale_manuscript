#!/usr/bin/env python3
"""Transfer blank space above D to G; frozen results and encodings unchanged."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import focus_sle_panel_d_rna as previous

plot = previous.plot
ROOT = previous.ROOT
SOURCE = ROOT / 'scinfodesign/outputs/319_sle_RNA_focused_main_panel'
OUT = ROOT / 'scinfodesign/outputs/320_sle_more_space_panel_G'
FIG = OUT / 'figures'
LABELS = [(20,22,'A'), (20,163,'B'), (440,163,'C'), (20,338,'D'),
          (20,485,'E'), (465,485,'F'), (20,775,'G')]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def panel_d():
    raw = pd.read_csv(SOURCE/'PANEL_D_MAIN_PER_REPEAT.csv')
    summary = pd.read_csv(SOURCE/'PANEL_D_MAIN_MEAN_SD.csv')
    fig = plt.figure(figsize=(800/72, 123/72))
    for index, (metric, label, direction) in enumerate(previous.SPECS):
        # Keep the actual axes, labels, data and marks at their previous sizes.
        ax = fig.add_axes([(44+index*153)/800, 32/123, 124/800, 78/123])
        previous.bars(ax, raw, summary, metric)
        ax.set_title(label, fontsize=9.2, pad=6)
        top = float(raw[raw.metric.eq(metric)].value.max()*1.17)
        if metric == 'DE_recovery':
            top = 100
            ax.set_yticks([0,50,100])
        else:
            ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax.set_ylim(0,top)
    plot.save(fig, 'Panel_D_RNA_comparisons')

def panel_g():
    old = plot.plot.OLD
    rows = pd.read_csv(old/'de/DISPLAY_ROWS_LOCK.csv').sort_values('display_row')
    rows = rows[~rows.module.eq('Unassigned')].reset_index(drop=True)
    source = pd.read_csv(old/'de/FIGURE_DISPLAY_SOURCE_ALL_REPEATS.csv')
    mapping = plot.plot.oldplot.columns(pd.read_csv(old/'THRESHOLD_DESIGNS.csv'))
    assert len(rows) == 24 and len(mapping) == 10
    fig = plt.figure(figsize=(800/72,235/72))
    ax = fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,800), ylim=(235,0))
    ax.axis('off')
    norm = Normalize(-3,3)
    cmap = plt.get_cmap('RdBu_r')
    frames = []
    centers = np.array([159,193,216,239,267,290,313,341,364,387])
    for half in range(2):
        offset = half*400
        subset_rows = rows.iloc[half*12:(half+1)*12]
        positions = {}
        for block, (module, group) in enumerate(subset_rows.groupby('module',sort=False)):
            module_y = 48+block*54
            ax.text(offset+8,module_y,module.replace('Monocyte','Mono.'),
                    fontsize=9.2,va='center',color='#222')
            for index, row in enumerate(group.itertuples(index=False)):
                y = module_y+12+index*10
                positions[row.reference_id] = y
                ax.text(offset+8,y,row.gene,fontsize=9,va='center',color='#18222e')
                ax.text(offset+72,y,row.cell_type,fontsize=8.5,ha='center',va='center',color='#18222e')
                ancestry = 'Asian' if row.ancestry == 'Asian' else 'EA'
                ax.text(offset+115,y,ancestry,fontsize=8.5,ha='center',va='center',color='#18222e')
        for x, text, alignment in [(8,'Gene','left'),(72,'Cell type','center'),(115,'Ancestry','center'),(159,'Full','center')]:
            ax.text(offset+x,35,text,ha=alignment,va='center',fontsize=8.6)
        ax.plot([offset+177]*2,[45,203],color='#bbb',lw=.45)
        for g, global_threshold in enumerate([.30,.50,.75]):
            xs = centers[1+3*g:4+3*g]+offset
            ax.text(xs.mean(),9,f'Global = {global_threshold:.2f}',ha='center',va='center',fontsize=8.9)
            ax.plot([xs[0]-8,xs[-1]+8],[18,18],color='#777',lw=.45)
            ax.text(xs.mean(),25,'Local',ha='center',va='center',fontsize=8.6)
            for x,l in zip(xs,[.20,.40,.60]):
                ax.text(x,35,f'{l:.2f}',ha='center',va='center',fontsize=8.3)
        ids = subset_rows.reference_id.tolist()
        ys = np.array([positions[i] for i in ids])
        for c in mapping.itertuples(index=False):
            data = source[source.dataset_id.eq(c.dataset_id)&source['repeat'].eq(0)]
            data = data.set_index('reference_id').loc[ids].copy()
            expected = data.estimable & data.FDR.lt(.05) & data.logFC.abs().gt(.5) & (np.sign(data.logFC)==np.sign(data.full_logFC))
            np.testing.assert_array_equal(data.retained,expected)
            data['column'] = c.column
            frames.append(data.reset_index())
            for recovered in [True,False]:
                mask = data.estimable.to_numpy(bool)&data.retained.eq(recovered).to_numpy(bool)
                if mask.any():
                    ax.scatter(np.full(mask.sum(),offset+centers[c.column]),ys[mask],s=40,
                        facecolors=cmap(norm(data.loc[mask,'logFC'])) if recovered else 'white',
                        edgecolors='#444',linewidths=.7,zorder=3)
            mask = ~data.estimable.to_numpy(bool)
            if mask.any():
                ax.scatter(np.full(mask.sum(),offset+centers[c.column]),ys[mask],s=30,marker='x',c='#444',lw=.7)
    displayed = pd.concat(frames,ignore_index=True)
    assert len(displayed) == 240 and not displayed.duplicated(['reference_id','column']).any()
    # Check every effect and recovery state against the published source table.
    ref = pd.read_csv(old/'figures/PANEL_F_DISPLAY_SOURCE.csv')
    check = displayed.merge(ref,on=['reference_id','column'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(check) == 240
    for col in ['logFC','FDR']:
        np.testing.assert_allclose(check[col+'_new'],check[col+'_old'],atol=1e-14,rtol=1e-12,equal_nan=True)
    np.testing.assert_array_equal(check.retained_new,check.retained_old)
    handles = [Line2D([],[],marker='o',linestyle='none',markersize=6.3,markerfacecolor=face,
        markeredgecolor='#444',markeredgewidth=.7,label=label)
        for face,label in [('#777','Recovered'),('white','Not recovered')]]
    fig.legend(handles=handles,loc='center left',bbox_to_anchor=(.40,15/235),frameon=False,
               ncol=2,fontsize=8,handletextpad=.6,columnspacing=1.4)
    cax = fig.add_axes([.735,19/235,.15,4.9/235])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal')
    cb.outline.set_linewidth(.4)
    cb.set_ticks([-3,0,3])
    cb.ax.tick_params(labelsize=7.3,length=2,pad=2)
    cb.set_label('Recovered effect (log₂FC)',fontsize=7.5,labelpad=2)
    displayed.to_csv(FIG/'PANEL_G_DISPLAY_SOURCE.csv',index=False)
    plot.save(fig,'Panel_G_recovery')

def compose():
    layout = plot.plot.layout
    layout.OUT = FIG
    page = layout.Page(800,1005)
    original = json.loads((SOURCE/'figures/COMPOSITION_AUDIT.json').read_text())
    tops = [12,150,150,337,470,470,760]
    heights = [r['height'] for r in original['placements']]
    heights[3],heights[6] = 123,235
    for i,rec in enumerate(original['placements']):
        page.place(FIG/Path(rec['source']).name,rec['x'],tops[i],rec['width'],(rec['width'],heights[i]))
    for x,y,label in LABELS:
        page.letter(x,y,label)
    page.tex = [s.replace(r'\fontsize{11}{13}',r'\fontsize{16}{18}') for s in page.tex]
    page.save('Figure_5_SLE_USD_20repeats')
    shutil.copy2(FIG/'Figure_5_SLE_USD_20repeats.png',FIG/'Figure_5_SLE_USD_20repeats_preview.png')
    subprocess.run(['pdftocairo','-png','-r','600','-singlefile',str(FIG/'Figure_5_SLE_USD_20repeats.pdf'),str(FIG/'Figure_5_SLE_USD_20repeats')],check=True)
    audit = dict(page_size_bp=[800,1005],placements=page.records,panel_letters=LABELS,
                 layout_only=True,unchanged_panel_content=['A','B','C','E','F'],
                 D_top_padding_removed_bp=22,G_height_old_bp=200,G_height_new_bp=235,
                 G_gene_row_spacing_bp=10,G_verified_points=240)
    (FIG/'COMPOSITION_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    plot.LABELS = LABELS
    plot.export_ppt()
    ppt = OUT/'pptx/Figure_5_SLE_multimetric_editable_panels.pptx'
    with ZipFile(ppt) as z:
        files = {n:z.read(n) for n in z.namelist()}
    presentation = ET.fromstring(files['ppt/presentation.xml'])
    presentation.find(f'{{{plot.plot.package.P}}}sldSz').set('cy',str(plot.plot.ppt.emu(1005)))
    files['ppt/presentation.xml'] = ET.tostring(presentation)
    target = ppt.with_name('Figure_5_SLE_USD_20repeats_editable_panels.pptx')
    with ZipFile(target,'w',ZIP_DEFLATED) as z:
        for name,value in files.items():z.writestr(name,value)
    ppt.unlink()
    audit = json.loads((OUT/'pptx/AUDIT.json').read_text())
    audit['page_size_bp'] = [800,1005]
    (OUT/'pptx/AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')

def main():
    if OUT.exists():raise FileExistsError(OUT)
    shutil.copytree(SOURCE,OUT,ignore=shutil.ignore_patterns('*.zip','*.log','*.aux','DELIVERY_SHA256.json'))
    plot.OUT=OUT; plot.FIG=FIG; plot.plot.OUT=OUT; plot.plot.FIG=FIG
    plot.plot.style()
    panel_d();panel_g();compose()
    for path in SOURCE.glob('*.csv'):
        assert sha(path) == sha(OUT/path.name)
    for name in ['A_workflow','B_retention_surfaces','C_minimum_cost','E_abundance_IFN','F_IFN_associations']:
        assert sha(FIG/f'Panel_{name}.pdf') == sha(SOURCE/'figures'/f'Panel_{name}.pdf')
    audit = json.loads((SOURCE/'PUBLICATION_AUDIT.json').read_text())
    audit.update(main_PDF_sha256=sha(FIG/'Figure_5_SLE_USD_20repeats.pdf'),
        modified_main_panels=['D','G'],only_presentation_changed=True,all_original_result_CSVs_byte_identical=True,
        layout_revision='Remove 22 bp of D top padding; move E/F up 30 bp; add 35 bp to G',
        G_points_verified_against_published_source=240)
    (OUT/'PUBLICATION_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    (OUT/'README_CN.md').write_text('本版仅调整布局：收紧D上方空白，E/F上移，G高度从200增加至235 bp，并增加基因行距。数据、统计、24个条目、九组阈值、20次重复均未改变。\n\n'+(SOURCE/'README_CN.md').read_text())
    shutil.copy2(__file__,OUT/Path(__file__).name)
    for _ in range(2):
        check = subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','check.tex'],
            cwd=OUT/'manuscript_check',capture_output=True,text=True)
        assert check.returncode == 0,check.stdout[-2000:]
    files = [p for p in OUT.rglob('*') if p.is_file() and p.suffix not in ['.zip','.log','.aux'] and p.name!='DELIVERY_SHA256.json']
    (OUT/'DELIVERY_SHA256.json').write_text(json.dumps({str(p.relative_to(OUT)):sha(p) for p in files},indent=2)+'\n')
    print('PASS: layout only; 240 G points verified; all source CSVs unchanged.',flush=True)

if __name__ == '__main__':main()
