#!/usr/bin/env python3
"""Simplify C without changing the twenty-repeat analysis or any other panel."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,json,shutil,subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import revise_sle_cost_contours_multimetric as drawing
import convert_sle_reference_costs_usd as currency

ROOT=currency.ROOT
SOURCE=ROOT/'scinfodesign/outputs/314_sle_USD_twenty_repeats'
CURVE_SOURCE=ROOT/'scinfodesign/outputs/312_sle_reference_costs_USD/figures'
OUT=ROOT/'scinfodesign/outputs/315_sle_simplified_panel_C'
FIG=OUT/'figures'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def panel_c():
    f=pd.read_csv(CURVE_SOURCE/'PANEL_C_FROZEN_INFORMATION_BOUNDARIES.csv')
    contours=pd.read_csv(CURVE_SOURCE/'PANEL_C_COST_CONTOURS.csv')
    d=pd.read_csv(SOURCE/'THREE_DESIGNS_AND_PREDICTED_RETENTION.csv')
    selected=d[d.strategy.eq('RMT')].iloc[0]
    bridge=json.loads((ROOT/'scinfodesign/outputs/307_sle_monetary_cost_update/PROTOCOL_LOCK.json').read_text())['central_bridge']
    upper=float(drawing.plot.oldplot.umi_to_reads(drawing.plot.oldplot.U_MAX,bridge['u_infinity'],bridge['k_half_reads_per_cell']))
    fig=plt.figure(figsize=(400/72,180/72));ax=fig.add_axes([59/400,31/180,325/400,135/180])
    minimum=np.maximum(f.global_requirement_R,f.local_requirement_R)
    ax.fill_between(f.S,minimum,upper,where=np.isfinite(minimum)&(minimum<=upper),color='#E5F2EC',lw=0,zorder=0)
    kept=[]
    for cost in np.array([12000.,20000.,28000.])*currency.FX:
        c=contours[np.isclose(contours.cost_USD,cost,atol=1e-8,rtol=0)].sort_values('S')
        assert len(c)>0
        ax.plot(c.S,c.R,color='#C9CED3',lw=.8,zorder=1);kept.append(c)
    ax.plot(f.S,f.global_requirement_R,color='#6C4AA0',lw=1.5,zorder=2)
    ax.plot(f.S,f.local_requirement_R,color='#ED9717',lw=1.65,zorder=2)
    c=contours[np.isclose(contours.cost_USD,selected.cost_USD,atol=1e-8,rtol=0)].sort_values('S')
    assert len(c)>0
    ax.plot(c.S,c.R,color='#35A36D',lw=1.45,dashes=[4,2.5],zorder=3);kept.append(c)
    ax.scatter([selected.S_cells_per_donor],[selected.R_read_pairs_per_cell],marker='*',s=108,
        color='#D9604C',edgecolors='white',linewidths=.7,zorder=5)
    ax.annotate('RMT',(selected.S_cells_per_donor,selected.R_read_pairs_per_cell),xytext=(8,7),
        textcoords='offset points',fontsize=9,color='#333',ha='left',va='bottom')
    ax.text(300,2050,'Global',color='#6C4AA0',fontsize=8.5)
    ax.text(1650,3850,'Local',color='#ED9717',fontsize=8.5)
    ax.set_xlim(0,1800);ax.set_ylim(0,15400)
    ax.set_xticks([0,500,1000,1500]);ax.set_yticks([0,5000,10000,15000],['0','5,000','10,000','15,000'])
    ax.set_xlabel('Cells per donor',fontsize=9,labelpad=3)
    ax.set_ylabel('GEX read pairs per cell',fontsize=9,labelpad=3)
    drawing.clean_axis(ax);drawing.plot.save(fig,'Panel_C_minimum_cost')
    shutil.copy2(CURVE_SOURCE/'PANEL_C_FROZEN_INFORMATION_BOUNDARIES.csv',FIG/'PANEL_C_FROZEN_INFORMATION_BOUNDARIES.csv')
    pd.concat(kept,ignore_index=True).to_csv(FIG/'PANEL_C_DISPLAY_COST_CONTOURS_USD.csv',index=False)
    d[d.strategy.eq('RMT')].to_csv(FIG/'PANEL_C_SELECTED_POINT.csv',index=False)

def compose():
    audit=json.loads((SOURCE/'figures/COMPOSITION_AUDIT.json').read_text())
    layout=drawing.plot.layout;layout.OUT=FIG;page=layout.Page(*audit['page_size_bp'])
    for rec in audit['placements']:
        src=FIG/Path(rec['source']).name
        page.place(src,rec['x'],rec['top'],rec['width'],(rec['width'],rec['height']))
    for x,y,letter in audit['panel_letters']:page.letter(x,y,letter)
    page.tex=[x.replace(r'\fontsize{11}{13}',r'\fontsize{16}{18}') for x in page.tex]
    page.save('Figure_5_SLE_USD_20repeats')
    shutil.copy2(FIG/'Figure_5_SLE_USD_20repeats.png',FIG/'Figure_5_SLE_USD_20repeats_preview.png')
    subprocess.run(['pdftocairo','-png','-r','600','-singlefile',str(FIG/'Figure_5_SLE_USD_20repeats.pdf'),
        str(FIG/'Figure_5_SLE_USD_20repeats')],check=True)
    audit.update(placements=page.records,unchanged_panels=['A','B','D','E','F','G'],modified_panels=['C'])
    (FIG/'COMPOSITION_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    drawing.export_ppt()
    ppt=OUT/'pptx/Figure_5_SLE_multimetric_editable_panels.pptx'
    ppt.rename(ppt.with_name('Figure_5_SLE_USD_20repeats_editable_panels.pptx'))

def main():
    if OUT.exists():raise FileExistsError('Use a new output directory; preserve earlier figures')
    shutil.copytree(SOURCE,OUT,ignore=shutil.ignore_patterns('*.zip','*.aux','*.log'))
    drawing.OUT=OUT;drawing.FIG=FIG;drawing.plot.OUT=OUT;drawing.plot.FIG=FIG;drawing.plot.style()
    panel_c();compose()
    caption=(SOURCE/'Figure_5_caption.tex').read_text();start=caption.index(r'\textbf{(C)}');end=caption.index(r'\textbf{(D)}')
    caption=caption[:start]+r'''\textbf{(C)} Minimum-cost RMT design (star), with global and local information requirements (solid curves), equal-cost contours (gray), the minimum feasible cost contour (green dashed), and predicted feasibility (shading).
'''+caption[end:]
    (OUT/'Figure_5_caption.tex').write_text(caption)
    readme=(SOURCE/'README_CN.md').read_text().replace('主图A、B、C、E、F、G的内容保持不变。',
        '本版仅简化Panel C，其他面板及全部20次结果沿用314版本。')
    readme+='\nPanel C：去掉Deeper/More cells的点及标签、成本金额、图例和区域文字；仅保留RMT星号与Global/Local短标签，灰色等成本线由五条减为三条。数据、边界、预算及RMT位置均不变。\n'
    (OUT/'README_CN.md').write_text(readme)
    # Keep the caption/figure compilation preview current.
    check=OUT/'manuscript_check'
    for _ in range(2):
        p=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','check.tex'],cwd=check,capture_output=True,text=True)
        assert p.returncode==0,p.stdout[-2000:]
    for name in ['A_workflow','B_retention_surfaces','D_six_metrics','E_abundance_IFN','F_IFN_associations','G_recovery']:
        assert sha(FIG/f'Panel_{name}.pdf')==sha(SOURCE/'figures'/f'Panel_{name}.pdf')
    for p in SOURCE.glob('*.csv'):assert sha(p)==sha(OUT/p.name)
    text=subprocess.check_output(['pdftotext',str(FIG/'Panel_C_minimum_cost.pdf'),'-'],text=True)
    assert all(t not in text for t in ['Deeper','More cells','Cost contours','Predicted feasible','kUSD','$'])
    assert all(t in text for t in ['RMT','Global','Local'])
    audit=json.loads((SOURCE/'PUBLICATION_AUDIT.json').read_text())
    audit.update(main_PDF_sha256=sha(FIG/'Figure_5_SLE_USD_20repeats.pdf'),
        unchanged_main_panels=['A','B','D','E','F','G'],only_presentation_changed=True,
        panel_C=dict(comparison_points_removed=True,cost_amount_labels_removed=True,
            gray_cost_contours=3,selected_RMT_point_unchanged=True,information_boundaries_unchanged=True),
        all_twenty_repeat_result_CSVs_byte_identical=True)
    (OUT/'PUBLICATION_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    shutil.copy2(__file__,OUT/Path(__file__).name)
    files=[p for p in OUT.rglob('*') if p.is_file() and p.suffix not in ['.zip','.log','.aux'] and p.name!='DELIVERY_SHA256.json']
    manifest={str(p.relative_to(OUT)):sha(p) for p in files}
    (OUT/'DELIVERY_SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    package=OUT/'SLE_USD_20repeats_simplified_C_package.zip'
    with ZipFile(package,'w',ZIP_DEFLATED) as z:
        for p in files:z.write(p,str(p.relative_to(OUT)))
        z.write(OUT/'DELIVERY_SHA256.json','DELIVERY_SHA256.json')
    with ZipFile(package) as z:assert z.testzip() is None
    print('PASS: C simplified; all twenty-repeat results and the other six panels unchanged.',flush=True)

if __name__=='__main__':main()
