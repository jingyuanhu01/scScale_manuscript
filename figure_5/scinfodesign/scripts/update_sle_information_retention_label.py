"""Change only the current Panel B vertical-axis wording."""
from pathlib import Path
import json
import shutil
import numpy as np
import matplotlib.pyplot as plt
import compact_sle_manuscript_figure as original
import split_sle_k562_main_figures as layout

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / 'scinfodesign/outputs/300_sle_spacing_P_inline'
OUT = ROOT / 'scinfodesign/outputs/301_sle_information_retention_label'

def main():
    OUT.mkdir(parents=True, exist_ok=False)
    original.style.teacher.base.old.design.original.set_style()
    fig = original.schematic.draw_figure((370/72,180/72),show_letter=False)
    fig.canvas.draw()
    ax = fig.axes[0]
    depth_label = next(t for t in ax.texts if t.get_text()=='GEX read pairs per cell')
    bb = depth_label.get_window_extent(fig.canvas.get_renderer())
    clearance = 5 * fig.dpi / 72
    if bb.y0 < clearance:
        dy = clearance - bb.y0
        dx = dy / np.tan(np.radians(depth_label.get_rotation()))
        xy = depth_label.get_transform().transform(depth_label.get_position())
        depth_label.set_position(depth_label.get_transform().inverted().transform(xy+[dx,dy]))
    label = next(t for t in ax.texts if t.get_text()=='MI retention')
    before = original.style.teacher.geometry([ax])
    label.set_text('Information retention')
    assert original.style.teacher.geometry([ax]) == before
    fig.canvas.draw()
    bb = label.get_window_extent(fig.canvas.get_renderer())
    assert bb.x0 >= 0 and bb.y0 >= 0 and bb.x1 <= fig.bbox.width and bb.y1 <= fig.bbox.height
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/f'SLE_B_surfaces.{ext}',dpi=400,facecolor='white')
    plt.close(fig)
    audit = json.loads((PRIOR/'AUDIT.json').read_text())
    layout.OUT = OUT
    page = layout.Page(*audit['page_size_bp'])
    for i, r in enumerate(audit['placements']):
        src = OUT/'SLE_B_surfaces.pdf' if i==1 else Path(r['source'])
        page.place(src,r['x'],r['top'],r['width'],(r['width'],r['height']))
    for x,y,l in [(20,20,'A'),(20,197,'B'),(444,197,'C'),(20,394,'D'),(465,394,'E'),(20,719,'F')]:
        page.letter(x,y,l)
    page.tex=[line.replace(r'\fontsize{11}{13}',r'\fontsize{16}{18}') for line in page.tex]
    page.save('Figure_5_SLE_updated')
    for name in ['CAPTION_FIGURE5_ABCDEF.tex','P_VALUES_PLOTTED.csv']:
        shutil.copy2(PRIOR/name,OUT/name)
    audit.update(status='GENERATED',placements=page.records,
                 label_change={'panel':'B','old':'MI retention','new':'Information retention'},
                 other_panels_unchanged=True)
    (OUT/'AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    shutil.copy2(__file__,OUT/Path(__file__).name)

if __name__=='__main__':
    main()
