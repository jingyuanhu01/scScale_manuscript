#!/usr/bin/env python3
"""Add a compact cost-contour legend and the requested selected-design label."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,inspect,json,shutil,subprocess
from matplotlib.lines import Line2D
import simplify_sle_panel_c as previous

ROOT=previous.ROOT
SOURCE=ROOT/'scinfodesign/outputs/315_sle_simplified_panel_C'
OUT=ROOT/'scinfodesign/outputs/316_sle_panel_C_cost_legend'
FIG=OUT/'figures'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    if OUT.exists():raise FileExistsError('Preserve prior outputs')
    shutil.copytree(SOURCE,OUT,ignore=shutil.ignore_patterns('*.zip','*.aux','*.log'))
    previous.SOURCE=SOURCE;previous.OUT=OUT;previous.FIG=FIG
    previous.drawing.OUT=OUT;previous.drawing.FIG=FIG
    previous.drawing.plot.OUT=OUT;previous.drawing.plot.FIG=FIG
    previous.drawing.plot.style()
    source=inspect.getsource(previous.panel_c)
    assert source.count("ax.annotate('RMT',")==1
    source=source.replace("ax.annotate('RMT',","ax.annotate('RMT selected design',")
    needle="    drawing.clean_axis(ax);drawing.plot.save(fig,'Panel_C_minimum_cost')"
    assert source.count(needle)==1
    source=source.replace(needle,"""    ax.legend(handles=[
        Line2D([],[],color='#C9CED3',lw=.9,label='Equal-cost contours'),
        Line2D([],[],color='#35A36D',lw=1.45,dashes=[4,2.5],label='Minimum feasible budget')],
        loc='upper right',bbox_to_anchor=(.995,.995),fontsize=8,
        frameon=True,facecolor='white',edgecolor='none',framealpha=.92,
        borderpad=.45,handlelength=2.2,handletextpad=.6,labelspacing=.45)
"""+needle)
    namespace=dict(vars(previous));namespace['Line2D']=Line2D
    (OUT/'source_snapshot/Panel_C_with_legend.py').write_text(source)
    exec(compile(source,str(OUT/'source_snapshot/Panel_C_with_legend.py'),'exec'),namespace)
    namespace['panel_c']();previous.compose()
    readme=(SOURCE/'README_CN.md').read_text()
    readme=readme.replace('去掉Deeper/More cells的点及标签、成本金额、图例和区域文字；仅保留RMT星号与Global/Local短标签，灰色等成本线由五条减为三条。',
        '不显示Deeper/More cells的点及标签和成本金额；保留Global/Local短标签及三条淡灰等成本线，图例说明Equal-cost contours和Minimum feasible budget，星号标为RMT selected design。')
    (OUT/'README_CN.md').write_text(readme)
    check=OUT/'manuscript_check'
    for _ in range(2):
        result=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','check.tex'],cwd=check,capture_output=True,text=True)
        assert result.returncode==0,result.stdout[-1800:]
    for p in SOURCE.glob('*.csv'):assert sha(p)==sha(OUT/p.name)
    for name in ['A_workflow','B_retention_surfaces','D_six_metrics','E_abundance_IFN','F_IFN_associations','G_recovery']:
        assert sha(FIG/f'Panel_{name}.pdf')==sha(SOURCE/'figures'/f'Panel_{name}.pdf')
    text=subprocess.check_output(['pdftotext',str(FIG/'Panel_C_minimum_cost.pdf'),'-'],text=True)
    for label in ['Equal-cost contours','Minimum feasible budget','RMT selected design']:assert label in text
    assert 'Deeper' not in text and 'More cells' not in text
    audit=json.loads((SOURCE/'PUBLICATION_AUDIT.json').read_text())
    audit['main_PDF_sha256']=sha(FIG/'Figure_5_SLE_USD_20repeats.pdf')
    audit['panel_C'].update(legend_labels=['Equal-cost contours','Minimum feasible budget'],star_label='RMT selected design')
    (OUT/'PUBLICATION_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    shutil.copy2(__file__,OUT/Path(__file__).name)
    files=[p for p in OUT.rglob('*') if p.is_file() and p.suffix not in ['.zip','.log','.aux'] and p.name!='DELIVERY_SHA256.json']
    manifest={str(p.relative_to(OUT)):sha(p) for p in files}
    (OUT/'DELIVERY_SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    package=OUT/'SLE_USD_20repeats_panel_C_legend_package.zip'
    with ZipFile(package,'w',ZIP_DEFLATED) as z:
        for p in files:z.write(p,str(p.relative_to(OUT)))
        z.write(OUT/'DELIVERY_SHA256.json','DELIVERY_SHA256.json')
    with ZipFile(package) as z:assert z.testzip() is None
    print('PASS: cost legend and selected-design label; all results and other panels unchanged.',flush=True)

if __name__=='__main__':main()
