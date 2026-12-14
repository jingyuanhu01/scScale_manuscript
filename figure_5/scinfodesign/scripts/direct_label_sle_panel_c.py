#!/usr/bin/env python3
"""Label cost curves directly, without a legend box or text backgrounds."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,inspect,json,shutil,subprocess
from matplotlib.lines import Line2D
import simplify_sle_panel_c as previous

ROOT=previous.ROOT
SOURCE=ROOT/'scinfodesign/outputs/316_sle_panel_C_cost_legend'
OUT=ROOT/'scinfodesign/outputs/317_sle_panel_C_direct_labels'
FIG=OUT/'figures'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    if OUT.exists():raise FileExistsError('Preserve existing figures')
    shutil.copytree(SOURCE,OUT,ignore=shutil.ignore_patterns('*.zip','*.aux','*.log'))
    previous.SOURCE=SOURCE;previous.OUT=OUT;previous.FIG=FIG
    previous.drawing.OUT=OUT;previous.drawing.FIG=FIG
    previous.drawing.plot.OUT=OUT;previous.drawing.plot.FIG=FIG
    previous.drawing.plot.style()
    source=inspect.getsource(previous.panel_c)
    source=source.replace("ax.annotate('RMT',","ax.annotate('RMT selected design',")
    needle="    drawing.clean_axis(ax);drawing.plot.save(fig,'Panel_C_minimum_cost')"
    assert source.count(needle)==1
    source=source.replace(needle,"""    gray=contours[np.isclose(contours.cost_USD,12000*currency.FX,atol=1e-8,rtol=0)].sort_values('S')
    sx=610.; sy=float(np.interp(sx,gray.S,gray.R))
    left=ax.transData.transform((sx-10,np.interp(sx-10,gray.S,gray.R)))
    right=ax.transData.transform((sx+10,np.interp(sx+10,gray.S,gray.R)))
    angle=float(np.degrees(np.arctan2(right[1]-left[1],right[0]-left[0])))
    ax.annotate('Equal cost',(sx,sy),xytext=(-2,2),textcoords='offset points',
        rotation=angle,rotation_mode='anchor',ha='center',va='bottom',
        color='#858E96',fontsize=8.5)
    ax.legend(handles=[Line2D([],[],color='#35A36D',lw=1.45,dashes=[4,2.5],
        label='Minimum feasible\\nbudget')],loc='upper right',bbox_to_anchor=(.99,.985),
        fontsize=8.5,frameon=False,handlelength=2.2,handletextpad=.6,borderpad=.2)
"""+needle)
    (OUT/'source_snapshot/Panel_C_direct_labels.py').write_text(source)
    namespace=dict(vars(previous));namespace['Line2D']=Line2D
    exec(compile(source,str(OUT/'source_snapshot/Panel_C_direct_labels.py'),'exec'),namespace)
    namespace['panel_c']();previous.compose()
    caption=(SOURCE/'Figure_5_caption.tex').read_text().replace('equal-cost contours (gray)',
        'equal-cost curves (gray)')
    (OUT/'Figure_5_caption.tex').write_text(caption)
    readme=(SOURCE/'README_CN.md').read_text().replace(
        '图例说明Equal-cost contours和Minimum feasible budget',
        '直接在灰线旁标Equal cost、在绿线旁分行标Minimum feasible budget，不设置图例框或文字背景')
    (OUT/'README_CN.md').write_text(readme)
    check=OUT/'manuscript_check'
    for _ in range(2):
        result=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','check.tex'],cwd=check,capture_output=True,text=True)
        assert result.returncode==0,result.stdout[-1600:]
    for p in SOURCE.glob('*.csv'):assert sha(p)==sha(OUT/p.name)
    for name in ['A_workflow','B_retention_surfaces','D_six_metrics','E_abundance_IFN','F_IFN_associations','G_recovery']:
        assert sha(FIG/f'Panel_{name}.pdf')==sha(SOURCE/'figures'/f'Panel_{name}.pdf')
    text=subprocess.check_output(['pdftotext','-raw',str(FIG/'Panel_C_minimum_cost.pdf'),'-'],text=True)
    compact=''.join(text.split())
    for label in ['Equal cost','Minimum feasible','budget','RMT selected design']:
        assert ''.join(label.split()) in compact
    assert 'contour' not in text.lower() and 'Deeper' not in text and 'More cells' not in text
    audit=json.loads((SOURCE/'PUBLICATION_AUDIT.json').read_text())
    audit['main_PDF_sha256']=sha(FIG/'Figure_5_SLE_USD_20repeats.pdf')
    audit['panel_C'].pop('legend_labels',None)
    audit['panel_C'].update(gray_direct_label='Equal cost',green_key='Minimum feasible budget',legend_box=False,
        text_backgrounds=False,star_label='RMT selected design')
    (OUT/'PUBLICATION_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    shutil.copy2(__file__,OUT/Path(__file__).name)
    files=[p for p in OUT.rglob('*') if p.is_file() and p.suffix not in ['.zip','.log','.aux'] and p.name!='DELIVERY_SHA256.json']
    manifest={str(p.relative_to(OUT)):sha(p) for p in files}
    (OUT/'DELIVERY_SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    target=OUT/'SLE_USD_20repeats_direct_labels_package.zip'
    with ZipFile(target,'w',ZIP_DEFLATED) as z:
        for p in files:z.write(p,str(p.relative_to(OUT)))
        z.write(OUT/'DELIVERY_SHA256.json','DELIVERY_SHA256.json')
    with ZipFile(target) as z:assert z.testzip() is None
    print('PASS: direct transparent cost labels; other panels and twenty-repeat results unchanged.',flush=True)

if __name__=='__main__':main()
