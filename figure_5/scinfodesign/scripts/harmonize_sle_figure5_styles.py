"""Styling-only harmonization of the approved SLE Figure 5."""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import revise_sle_figure5_swap_ce_pvalues as teacher
import make_sle_panel_a_harmonized as schematic
import split_sle_k562_main_figures as layout

ROOT = teacher.ROOT
OUT = ROOT / 'scinfodesign/outputs/257_sle_style_harmonized'
PRIOR = ROOT / 'scinfodesign/outputs/256_sle_editable_panel_a_layout'
AUDIT = {}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save_panel(fig, stem):
    for ext in ['pdf', 'svg']:
        fig.savefig(OUT / f'{stem}.{ext}', facecolor='white')
    plt.close(fig)


def associations():
    w, h = 350, 350
    fig, axes, before = teacher.native_axes('C', w, h, [4, 6, 5, 7])
    rects = [(40, 209, 128, 99), (212, 209, 128, 99),
             (40, 49, 128, 99), (212, 49, 128, 99)]
    for i, (a, (x, y, aw, ah)) in enumerate(zip(axes, rects)):
        a.set_position([x/w, y/h, aw/w, ah/h])
        a.tick_params(labelsize=8, colors='#333333')
        a.set_xticks([-1, 0, 1]); a.set_yticks([0, 10, 20, 30])
        a.set_xlabel('Pan-IFN score' if i < 2 else 'Monocyte IFN score', fontsize=8)
        a.set_ylabel('Naive CD4 T (%)' if i % 2 == 0 else '', fontsize=9)
        if i % 2 == 0:
            a.yaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
        for t in a.texts:
            t.set_fontsize(8)
    for a, label in zip(axes[:2], ['Full data', 'Selected design']):
        a.set_title(label, fontsize=10, fontweight='bold', color='black', pad=8)
    fig.legend(handles=[
        Line2D([], [], marker='o', linestyle='', color='#E39A26', label='Asian'),
        Line2D([], [], marker='o', linestyle='', color='#4C78A8', label='European')],
        loc='lower center', ncol=2, fontsize=8, frameon=False,
        bbox_to_anchor=(.55, .005))
    assert teacher.geometry(axes) == before
    AUDIT['C'] = {'data_geometry_sha256': before, 'geometry_unchanged': True}
    save_panel(fig, 'SLE_C_associations')


def comparisons():
    w, h = 780, 245
    fig, axes, before = teacher.native_axes('E', w, h, [0, 1, 2, 3])
    table = pd.read_csv(teacher.EVALUATION / 'BIOLOGICAL_SENTINEL_EFFECTS.csv')
    table = table[table.stratum == 'meta_IVW'].set_index(['dataset_id', 'endpoint_id'])
    records = []
    rects = [(52, 150, 310, 70), (447, 150, 310, 70),
             (52, 35, 310, 70), (447, 35, 310, 70)]
    for i, (a, (x, y, aw, ah)) in enumerate(zip(axes, rects)):
        a.set_position([x/w, y/h, aw/w, ah/h])
        a.tick_params(labelsize=8, colors='#333333')
        dataset = teacher.FULL if i % 2 == 0 else teacher.OPTIMAL
        composition = i < 2
        endpoints = (['BIO1_NAIVE_CD4', 'BIO2_CLASSICAL_MONOCYTE', 'BIO3_GZMH_CD8']
                     if composition else ['BIO4_CM_UP_PAN', 'BIO5_CM_UP_MONOCYTE'])
        for t in list(a.texts):
            t.remove()
        if composition:
            a.set_xticks([0, 1, 2], ['Naive CD4 T', 'Classical mono.', 'GZMH+ cyto. T'])
            a.set_ylabel('Cell abundance (%)' if i % 2 == 0 else '', fontsize=8, labelpad=3)
            a.set_yticks([0, 20, 40, 60])
        else:
            a.set_xticks([0, 1], ['Pan-IFN', 'Monocyte\nIFN'])
            a.set_ylabel('IFN module score' if i % 2 == 0 else '', fontsize=8, labelpad=3)
        a.yaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
        for j, endpoint in enumerate(endpoints):
            row = table.loc[(dataset, endpoint)]
            a.text(j, 1.12, teacher.p_label(float(row.p)),
                   transform=a.get_xaxis_transform(), ha='center', va='top',
                   fontsize=8.5, clip_on=False)
            records.append(dict(new_panel='E', dataset_id=dataset, endpoint_id=endpoint,
                                estimate=float(row.estimate), se=float(row.se), p=float(row.p),
                                displayed_p=teacher.p_label(float(row.p)), n=int(row.n),
                                stratum='meta_IVW'))
    for x, label in [(207, 'Full data'), (602, 'Selected design')]:
        fig.text(x/w, 237/h, label, fontsize=10, fontweight='bold',
                 color='black', ha='center')
    axes[1].legend(handles=[
        Patch(facecolor='#4C78A8', alpha=.7, label='Healthy'),
        Patch(facecolor=teacher.base.old.design.original.SELECTED, alpha=.7, label='SLE')],
        loc='upper right', fontsize=8, ncol=2, frameon=False, handlelength=1,
        columnspacing=.7, handletextpad=.3, borderpad=.1)
    assert teacher.geometry(axes) == before
    expected = pd.read_csv(PRIOR / 'P_VALUES_PLOTTED.csv').sort_values(['dataset_id', 'endpoint_id'])
    recorded = pd.DataFrame(records).sort_values(['dataset_id', 'endpoint_id'])
    for name in ['estimate', 'se', 'p', 'n']:
        np.testing.assert_allclose(recorded[name], expected[name], rtol=1e-14, atol=0)
    np.testing.assert_array_equal(recorded.displayed_p, expected.displayed_p)
    pd.DataFrame(records).to_csv(OUT / 'P_VALUES_PLOTTED.csv', index=False)
    AUDIT['E'] = {'data_geometry_sha256': before, 'geometry_unchanged': True,
                  'all_ten_p_values_and_labels_unchanged': True}
    save_panel(fig, 'SLE_E_comparisons')


def matrix():
    m = teacher.base.old.matrix
    source = pd.read_csv(m.SOURCE / 'FIGURE_DISPLAY_SOURCE_ALL_REPEATS.csv')
    rows = pd.read_csv(m.SOURCE / 'DISPLAY_ROWS_LOCK.csv').sort_values('display_row')
    rows = rows[rows.module != 'Unassigned'].reset_index(drop=True)
    mapping = m.columns(pd.read_csv(m.SOURCE / 'THRESHOLD_DESIGNS.csv'))
    fig, frame = m.draw(rows, source, mapping, 0)
    before = teacher.geometry(fig.axes[:2])
    fig.set_size_inches(440/72, 350/72)
    meta, ax, cax = fig.axes
    meta.set_position([.015, .105, .325, .77])
    ax.set_position([.365, .105, .62, .77])
    for t in meta.texts:
        t.set_fontsize(7 if t.get_text() in ['Gene', 'Cell type', 'Ancestry'] else 8)
    for t in ax.texts:
        t.set_fontsize(8)
        if t.get_text().startswith('Global ='):
            t.set_y(1.13)
    ax.set_xticks(mapping.x, ['Full' if i == 0 else f'{v:.2f}'
                             for i, v in enumerate(mapping.tau_L)])
    ax.tick_params(axis='x', labelsize=7.5, colors='#333333')
    for g in [.30, .50, .75]:
        part = mapping[np.isclose(mapping.tau_G, g)]
        ax.text(part.x.mean(), 1.065, 'Local', transform=ax.get_xaxis_transform(),
                fontsize=7.5, ha='center', va='center', clip_on=False)
    cax.set_position([.73, .057, .24, .014])
    cax.xaxis.label.set_fontsize(7)
    fig.legends[0].set_bbox_to_anchor((.31, .025))
    for t in fig.legends[0].get_texts():
        t.set_fontsize(8)
    assert teacher.geometry([meta, ax]) == before
    ref = pd.read_csv(ROOT / 'scinfodesign/outputs/233_split_SLE_K562/SLE_D_DISPLAY_SOURCE.csv')
    cmp = frame.merge(ref, on=['reference_id', 'column'], suffixes=('_new', '_old'),
                      validate='one_to_one')
    assert len(cmp) == 240
    for name in ['logFC', 'FDR', 'full_logFC', 'full_FDR']:
        np.testing.assert_allclose(cmp[name+'_new'], cmp[name+'_old'],
                                   rtol=1e-12, atol=1e-15, equal_nan=True)
    np.testing.assert_array_equal(cmp.retained_new, cmp.retained_old)
    frame.to_csv(OUT / 'SLE_D_DISPLAY_SOURCE.csv', index=False)
    mapping.to_csv(OUT / 'SLE_D_COLUMN_MAPPING.csv', index=False)
    AUDIT['D'] = {'data_geometry_sha256': before, 'geometry_unchanged': True,
                  'verified_unchanged_matrix_entries': 240,
                  'local_header_once_per_global_group': True}
    save_panel(fig, 'SLE_D_retention')


def main():
    if OUT.exists():
        raise FileExistsError('Preserve existing figure versions: choose a new output directory.')
    OUT.mkdir(parents=True)
    sources = [PRIOR / 'Figure_5_SLE_layout_adjusted.pdf', PRIOR / 'P_VALUES_PLOTTED.csv',
               ROOT / 'scinfodesign/outputs/240_fig3_a_corner/Panel_AB.pdf']
    hashes = {str(p): digest(p) for p in sources}
    teacher.base.old.design.original.set_style()
    mpl.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    associations(); comparisons(); matrix()
    schematic.build(str(OUT / 'Panel_A_harmonized'), show_letter=False)
    old = json.loads((PRIOR / 'AUDIT.json').read_text())
    assert schematic.PARAMS == {k: tuple(v) for k, v in old['schematic_parameters_unchanged'].items()}
    np.testing.assert_allclose(schematic.selected_design(), old['schematic_star_coordinates'], atol=0, rtol=0)
    for key in ['G', 'L']:
        u, v = schematic.requirement_curve(key)
        np.testing.assert_allclose(schematic.retention(key, u, v), schematic.PARAMS[key][2], atol=2e-6)
    layout.OUT = OUT
    page = layout.Page(800, 850)
    page.place(OUT / 'Panel_A_harmonized.pdf', 15, 20, 370, (370, 212))
    scale = 770 / 690
    page.place(sources[2], 15+332*scale, 20, 358*scale, (690, 190), (332, 0, 358, 190))
    page.letter(20, 24, 'A'); page.letter(444, 24, 'B')
    page.place(OUT / 'SLE_C_associations.pdf', 0, 245, 350, (350, 350)); page.letter(20, 266, 'C')
    page.place(OUT / 'SLE_D_retention.pdf', 355, 245, 440, (440, 350)); page.letter(365, 266, 'D')
    page.place(OUT / 'SLE_E_comparisons.pdf', 10, 605, 780, (780, 245)); page.letter(20, 624, 'E')
    for i, line in enumerate(page.tex):
        if r'\makebox(0,0)[lb]' in line:
            page.tex[i] = line.replace(r'\fontsize{11}{13}', r'\fontsize{16}{18}')
    page.save('Figure_5_SLE_harmonized')
    for name in ['CAPTION_FIGURE5.tex', 'UPDATED_PANEL_REFERENCES.tex']:
        shutil.copy2(PRIOR / name, OUT / name)
    assert all(digest(p) == hashes[str(p)] for p in sources)
    AUDIT.update(status='AWAITING_VISUAL_REVIEW', statistics_recomputed=False,
                 original_files_unchanged=True, source_sha256=hashes,
                 group_headers={'text': ['Full data', 'Selected design'],
                                'size_pt': 10, 'weight': 'bold', 'color': 'black'},
                 A_schematic_model_and_selected_point_unchanged=True,
                 A_left_padding=[.72, .58], legend_size_pt=8, placements=page.records)
    (OUT / 'AUDIT.json').write_text(json.dumps(AUDIT, indent=2) + '\n')
    for src in [Path(__file__), Path(schematic.__file__)]:
        shutil.copy2(src, OUT / src.name)
    print(json.dumps(AUDIT, indent=2))


if __name__ == '__main__':
    main()
