"""Compact the current SLE page using native axes; no statistical changes."""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import harmonize_sle_figure5_styles as style
import make_sle_panel_a_legend_sR as schematic
import split_sle_k562_main_figures as layout

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / 'scinfodesign/outputs/280_sle_recovered_legend'
OUT = ROOT / 'scinfodesign/outputs/295_sle_compact_manuscript'
AUDIT = {}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save_native(fig, stem):
    axes = ([fig.axes[i] for i in [0,2,1,3]]
            if stem == 'SLE_C_associations' else fig.axes)
    checked_axes = axes[:2] if stem == 'SLE_D_retention' else axes
    before = style.teacher.geometry(checked_axes)
    if stem == 'SLE_C_associations':
        w, h = 350, 320
        fig.set_size_inches(w/72, h/72)
        for ax, (x, y, aw, ah) in zip(axes, [(40,186,128,99), (212,186,128,99),
                                               (40,47,128,99), (212,47,128,99)]):
            ax.set_position([x/w, y/h, aw/w, ah/h])
        fig.legends[0].set_bbox_to_anchor((.55, .005))
    elif stem == 'SLE_E_comparisons':
        w, h = 780, 230
        fig.set_size_inches(w/72, h/72)
        for ax, (x, y, aw, ah) in zip(fig.axes, [(52,135,310,70), (447,135,310,70),
                                               (52,33,310,70), (447,33,310,70)]):
            ax.set_position([x/w, y/h, aw/w, ah/h])
        assert [t.get_text() for t in fig.texts] == ['Full data', 'Selected design']
        for text, x in zip(fig.texts, [207, 602]):
            text.set_position((x/w, 222/h))
    elif stem == 'SLE_D_retention':
        w, h = 440, 320
        fig.set_size_inches(w/72, h/72)
        meta, ax, cax = fig.axes
        meta.set_position([.015,34/h,.325,249/h])
        ax.set_position([.365,34/h,.62,249/h])
        cax.set_position([.73,19/h,.24,4.9/h])
        fig.legends[0].set_bbox_to_anchor((.31,8/h))
    else:
        raise ValueError(stem)
    after = style.teacher.geometry(checked_axes)
    assert before == after
    AUDIT[stem] = dict(data_geometry_sha256=after, geometry_unchanged=True, size_bp=[w,h])
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT / f'{stem}.{ext}', dpi=300, facecolor='white')
    plt.close(fig)


def panel_b():
    d = style.teacher.base.old.design
    d.STEP5 = d.PLANNING = ROOT / 'scinfodesign/outputs/185_sle_retrospective_256_rebuild/planning'
    w, h = 400, 180
    fig = plt.figure(figsize=(w/72,h/72))
    ax = fig.add_axes([63/w,32/h,320/w,132/h])
    d.draw_reads_landscape(ax)
    ax.set_title(''); ax.set_title('',loc='left')
    extra, region, glob, local, star = list(ax.collections)
    extra.remove()
    for p in list(ax.patches): p.remove()
    ax.get_legend().remove()
    region.set_alpha(.25); glob.set_linewidth(1.55); local.set_linewidth(1.67)
    ax.lines[0].set_linewidth(1.34); ax.lines[0].set_dashes([4,3])
    star.set_sizes([112]); star.set_linewidths([.78])
    ax.grid(False); ax.set_xlim(0,5000); ax.set_ylim(500,15000)
    ax.set_xticks([0,2500,5000]); ax.set_yticks([500,5000,10000,15000])
    ax.tick_params(labelsize=8,length=3,width=.65,pad=3)
    ax.set_xlabel('Cells per donor',fontsize=9,labelpad=4)
    ax.set_ylabel('Raw GEX read pairs per cell',fontsize=9,labelpad=4)
    sx, sy = map(float, star.get_offsets()[0])
    opt = d.load_optimum()['selected_design']
    np.testing.assert_allclose([sx,sy],[opt['S_cells_per_donor'],opt['R_raw_GEX_read_pairs_per_cell']])
    ax.annotate('Minimum-budget design',(sx,sy),xytext=(6,9),textcoords='offset points',fontsize=8)
    ax.text(3100,2200,'Local',fontsize=8,color=d.GZMH)
    ax.text(160,2200,'Global',fontsize=8,color='#6C4AA0')
    ax.text(3200,12200,'Feasible region',fontsize=8.4,color='#73857B',ha='center')
    ax.annotate('Minimum\nbudget',(850,sx*sy/850),xytext=(120,6300),fontsize=8,color=d.GREEN,
                arrowprops={'arrowstyle':'-','color':d.GREEN,'lw':.67})
    before = style.teacher.geometry([ax])
    # Check the identical scientific geometry against the same renderer at the old aspect ratio.
    ref_fig = plt.figure(figsize=(690/72,190/72))
    ref = ref_fig.add_axes([384/690,32/190,286/690,148/190])
    d.draw_reads_landscape(ref)
    ref.collections[0].remove()
    assert style.teacher.geometry([ref]) == before
    plt.close(ref_fig)
    AUDIT['B'] = dict(data_geometry_sha256=before, original_curve_geometry_verified=True,
                      star=[sx,sy], size_bp=[w,h])
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/f'SLE_B_design.{ext}',dpi=300,facecolor='white')
    plt.close(fig)


def main():
    if (OUT/'AUDIT.json').exists() and json.loads((OUT/'AUDIT.json').read_text())['status']=='COMPLETE_VISUALLY_REVIEWED':
        raise FileExistsError(OUT)
    OUT.mkdir(parents=True,exist_ok=True)
    prior = json.loads((PRIOR/'AUDIT.json').read_text())
    sources = [Path(r['source']) for r in prior['placements']]
    hashes = {str(p):digest(p) for p in sources}
    style.teacher.base.old.design.original.set_style()
    mpl.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none'})
    style.OUT = OUT
    old_save, old_draw = style.save_panel, style.teacher.base.old.matrix.draw
    def recovered_draw(*args,**kwargs):
        fig, frame = old_draw(*args,**kwargs)
        for legend in fig.legends:
            for text in legend.get_texts():
                text.set_text({'Retained':'Recovered','Not retained':'Not recovered'}.get(text.get_text(),text.get_text()))
        fig.axes[-1].set_xlabel('Recovered effect (log₂FC)')
        return fig, frame
    style.save_panel = save_native
    style.teacher.base.old.matrix.draw = recovered_draw
    try:
        style.associations(); style.comparisons(); style.matrix()
    finally:
        style.save_panel = old_save
        style.teacher.base.old.matrix.draw = old_draw
    for label, stem in [('C','SLE_C_associations'),('D','SLE_D_retention'),('E','SLE_E_comparisons')]:
        assert AUDIT[stem]['data_geometry_sha256'] == prior[label]['data_geometry_sha256']
    panel_b()
    fig = schematic.draw_figure((370/72,180/72),show_letter=False)
    fig.canvas.draw()
    ax = fig.axes[0]
    depth_label = next(t for t in ax.texts if t.get_text()=='GEX read pairs per cell')
    bb = depth_label.get_window_extent(fig.canvas.get_renderer())
    bottom_clearance = 5 * fig.dpi / 72
    if bb.y0 < bottom_clearance:
        dy = bottom_clearance - bb.y0
        dx = dy / np.tan(np.radians(depth_label.get_rotation()))
        xy = depth_label.get_transform().transform(depth_label.get_position())
        depth_label.set_position(depth_label.get_transform().inverted().transform(xy+[dx,dy]))
    fig.canvas.draw()
    assert depth_label.get_window_extent(fig.canvas.get_renderer()).y0 >= bottom_clearance-1e-7
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/f'SLE_A_schematic.{ext}',dpi=400,facecolor='white')
    plt.close(fig)
    layout.OUT = OUT
    page = layout.Page(800,765)
    page.place(OUT/'SLE_A_schematic.pdf',15,12,370,(370,180))
    page.place(OUT/'SLE_B_design.pdf',385,12,400,(400,180))
    page.place(OUT/'SLE_C_associations.pdf',0,202,350,(350,320))
    page.place(OUT/'SLE_D_retention.pdf',355,202,440,(440,320))
    page.place(OUT/'SLE_E_comparisons.pdf',10,530,780,(780,230))
    for x,y,label in [(20,24,'A'),(444,24,'B'),(20,223,'C'),(365,223,'D'),(20,549,'E')]:
        page.letter(x,y,label)
    for i,line in enumerate(page.tex):
        if r'\makebox(0,0)[lb]' in line:
            page.tex[i] = line.replace(r'\fontsize{11}{13}',r'\fontsize{16}{18}')
    page.save('Figure_5_SLE_compact')
    old_p = pd.read_csv(PRIOR/'P_VALUES_PLOTTED.csv').sort_values(['dataset_id','endpoint_id'])
    new_p = pd.read_csv(OUT/'P_VALUES_PLOTTED.csv').sort_values(['dataset_id','endpoint_id'])
    np.testing.assert_allclose(old_p.p,new_p.p,rtol=1e-14,atol=0)
    np.testing.assert_array_equal(old_p.displayed_p,new_p.displayed_p)
    for name in ['CAPTION_FIGURE5.tex','UPDATED_PANEL_REFERENCES.tex']:
        shutil.copy2(PRIOR/name,OUT/name)
    assert all(digest(Path(p))==v for p,v in hashes.items())
    AUDIT.update(status='AWAITING_VISUAL_REVIEW',page_size_bp=[800,765],prior_page_size_bp=[800,850],
        page_height_reduction_percent=10.0, statistics_recomputed=False,optimization_rerun=False,
        cell_repeat_unchanged=0, all_ten_p_values_unchanged=True, panel_order_unchanged=True,
        original_files_unchanged=True, source_sha256=hashes, placements=page.records,
        schematic_parameters_unchanged=schematic.PARAMS, panel_letter_size_pt=16,
        A_depth_label_repositioned_along_axis_to_prevent_clipping=True,
        C_D_E_text_and_marker_sizes_unchanged=True)
    (OUT/'AUDIT.json').write_text(json.dumps(AUDIT,indent=2)+'\n')
    shutil.copy2(__file__,OUT/Path(__file__).name)
    print(json.dumps(AUDIT,indent=2),flush=True)


if __name__=='__main__': main()
