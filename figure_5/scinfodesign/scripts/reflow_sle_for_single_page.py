#!/usr/bin/env python3
"""Compact the seven-panel SLE figure; use frozen data and statistics only."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,inspect,json,shutil,subprocess
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle,FancyBboxPatch,Rectangle
from PIL import Image
import reflow_sle_d_whitespace_to_g as previous

plot=previous.plot
ROOT=previous.ROOT
SOURCE=ROOT/'scinfodesign/outputs/320_sle_more_space_panel_G'
OUT=ROOT/'scinfodesign/outputs/328_sle_single_page_layout'
FIG=OUT/'figures'
LABELS=[(20,15,'A'),(20,96,'B'),(391,96,'C'),(20,260,'D'),
        (20,400,'E'),(465,400,'F'),(20,670,'G')]
AUDIT={}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def human(ax,x,y,color,scale=1.):
    ax.add_patch(Circle((x,y),1.6*scale,fc=color,ec='none'))
    ax.add_patch(FancyBboxPatch((x-1.7*scale,y+2.2*scale),3.4*scale,7.2*scale,
        boxstyle='round,pad=0,rounding_size=.7',fc=color,ec='none'))
    for a,b,c,d in [(x-2.4*scale,y+3.5*scale,x-2.4*scale,y+8*scale),
                    (x+2.4*scale,y+3.5*scale,x+2.4*scale,y+8*scale),
                    (x-.9*scale,y+8*scale,x-.9*scale,y+13*scale),
                    (x+.9*scale,y+8*scale,x+.9*scale,y+13*scale)]:
        ax.plot([a,c],[b,d],c=color,lw=1.25*scale,solid_capstyle='round')

def workflow():
    fig=plt.figure(figsize=(800/72,80/72));ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,800),ylim=(80,0));ax.axis('off')
    xs=[52,203,359,523,678];ws=[125,130,140,130,115]
    original=Image.open(ROOT/'PA.png').convert('RGB');sx=original.width/2048;sy=original.height/410
    crop=original.crop((round(425*sx),round(73*sy),round(798*sx),round(198*sy)))
    instrument_bg=np.asarray(original)[round(60*sy),round(450*sx)]/255
    colors=['#EFF4FA',instrument_bg,'#EFF5E5','#E7EBF3','#E4EFED']
    borders=['#9BAED0','#B28B55','#88A059','#6C7D9C','#829491']
    for i,(x,w,face,border) in enumerate(zip(xs,ws,colors,borders)):
        ax.add_patch(FancyBboxPatch((x,4),w,74,boxstyle='round,pad=0,rounding_size=3',
            fc=face,ec=border,lw=.9))
        if i<4:ax.annotate('',xy=(xs[i+1]-3,40),xytext=(x+w+3,40),
            arrowprops=dict(arrowstyle='-|>',lw=.9,color='#333',mutation_scale=8))
    ax.text(xs[0]+ws[0]/2,16,'Select pilot group',ha='center',va='center',fontsize=10.7,fontweight='bold')
    for j in range(8):human(ax,xs[0]+14+13*j,38,'#2D772C' if j%2==0 else '#A32A27')
    ax.add_patch(Rectangle((xs[0]+60,33),51,22,fill=False,ec='#444',lw=.85))
    ax.text(xs[0]+85,28,'Pilot',ha='center',va='center',fontsize=8)
    for x,label,color in [(xs[0]+17,'Healthy','#2D772C'),(xs[0]+77,'SLE','#A32A27')]:
        ax.add_patch(Circle((x,67),2,fc=color,ec='none'))
        ax.text(x+5,67,label,va='center',fontsize=8.7)
    ax.text(xs[1]+ws[1]/2,16,'Pilot scRNA-seq',ha='center',va='center',fontsize=10.7,fontweight='bold')
    # Reuse the user's instrument drawings; do not stretch the raster strip.
    image_width=102;image_height=image_width*crop.height/crop.width
    image_left=xs[1]+(ws[1]-image_width)/2
    ax.imshow(crop,extent=(image_left,image_left+image_width,23+image_height,23),aspect='equal',zorder=2)
    ax.text(xs[1]+ws[1]/2,63,'Cells per donor $(s)$',ha='center',va='center',fontsize=9)
    ax.text(xs[1]+ws[1]/2,73,'Reads per cell $(R)$',ha='center',va='center',fontsize=9)
    ax.text(xs[2]+ws[2]/2,32,'Fit scaling laws\nSelect design $(s^*,R^*)$',ha='center',va='center',
        fontsize=10.7,fontweight='bold',linespacing=1.45)
    ax.text(xs[2]+ws[2]/2,65,'Panels B–C',ha='center',va='center',fontsize=9.5,color='#31828C')
    ax.text(xs[3]+ws[3]/2,16,'Reanalyze',ha='center',va='center',fontsize=10.7,fontweight='bold')
    for j in range(10):human(ax,xs[3]+15+11*j,36,'#2D772C' if j%2==0 else '#A32A27',.95)
    ax.text(xs[3]+ws[3]/2,67,'All donors at $(s^*,R^*)$',ha='center',va='center',fontsize=9.5)
    ax.text(xs[4]+ws[4]/2,33,'Recover biology',ha='center',va='center',fontsize=10.7,fontweight='bold')
    ax.text(xs[4]+ws[4]/2,65,'Panels E–G',ha='center',va='center',fontsize=9.5,color='#3182B8')
    plot.save(fig,'Panel_A_workflow')
    AUDIT['workflow']=dict(five_steps_preserved=True,old_display_height=130.24086818422447,
        new_display_height=80,original_instrument_artwork_reused=True,human_icons_are_schematic=True)

def minimum_cost():
    source=SOURCE/'figures'
    f=pd.read_csv(source/'PANEL_C_FROZEN_INFORMATION_BOUNDARIES.csv')
    contours=pd.read_csv(source/'PANEL_C_DISPLAY_COST_CONTOURS_USD.csv')
    selected=pd.read_csv(source/'PANEL_C_SELECTED_POINT.csv').iloc[0]
    bridge=json.loads((ROOT/'scinfodesign/outputs/307_sle_monetary_cost_update/PROTOCOL_LOCK.json').read_text())['central_bridge']
    upper=float(plot.plot.oldplot.umi_to_reads(plot.plot.oldplot.U_MAX,bridge['u_infinity'],bridge['k_half_reads_per_cell']))
    fig=plt.figure(figsize=(455/72,170/72));ax=fig.add_axes([56/455,30/170,389/455,127/170])
    minimum=np.maximum(f.global_requirement_R,f.local_requirement_R)
    ax.fill_between(f.S,minimum,upper,where=np.isfinite(minimum)&(minimum<=upper),color='#E5F2EC',lw=0,zorder=0)
    for cost,g in contours.groupby('cost_USD',sort=True):
        if np.isclose(cost,selected.cost_USD,rtol=0,atol=1e-8):continue
        g=g.sort_values('S');ax.plot(g.S,g.R,color='#C9CED3',lw=.8,zorder=1)
    ax.plot(f.S,f.global_requirement_R,color='#6C4AA0',lw=1.5,zorder=2)
    ax.plot(f.S,f.local_requirement_R,color='#ED9717',lw=1.65,zorder=2)
    selected_cost=contours[np.isclose(contours.cost_USD,selected.cost_USD,rtol=0,atol=1e-8)].sort_values('S')
    ax.plot(selected_cost.S,selected_cost.R,color='#35A36D',lw=1.45,dashes=[4,2.5],zorder=3)
    ax.scatter([selected.S_cells_per_donor],[selected.R_read_pairs_per_cell],marker='*',s=108,
        color='#D9604C',edgecolors='white',linewidths=.7,zorder=5)
    ax.annotate('RMT selected design',(selected.S_cells_per_donor,selected.R_read_pairs_per_cell),
        xytext=(8,7),textcoords='offset points',fontsize=9,color='#333',ha='left',va='bottom')
    ax.text(300,2050,'Global',color='#6C4AA0',fontsize=8.5)
    ax.text(1650,3850,'Local',color='#ED9717',fontsize=8.5)
    ax.set(xlim=(0,1800),ylim=(0,15400))
    ax.set_xticks([0,500,1000,1500]);ax.set_yticks([0,5000,10000,15000],['0','5,000','10,000','15,000'])
    ax.set_xlabel('Cells per donor',fontsize=9,labelpad=3);ax.set_ylabel('GEX read pairs per cell',fontsize=9,labelpad=3)
    gray=contours[np.isclose(contours.cost_USD,14192.4,rtol=0,atol=1e-8)].sort_values('S')
    sx=610.;sy=float(np.interp(sx,gray.S,gray.R))
    left=ax.transData.transform((sx-10,np.interp(sx-10,gray.S,gray.R)))
    right=ax.transData.transform((sx+10,np.interp(sx+10,gray.S,gray.R)))
    angle=float(np.degrees(np.arctan2(right[1]-left[1],right[0]-left[0])))
    ax.annotate('Equal cost',(sx,sy),xytext=(-2,2),textcoords='offset points',rotation=angle,
        rotation_mode='anchor',ha='center',va='bottom',color='#858E96',fontsize=8.5)
    ax.legend(handles=[Line2D([],[],color='#35A36D',lw=1.45,dashes=[4,2.5],label='Minimum feasible\nbudget')],
        loc='upper right',bbox_to_anchor=(.99,.985),fontsize=8.5,frameon=False,handlelength=2.2,handletextpad=.6,borderpad=.2)
    plot.clean_axis(ax);plot.save(fig,'Panel_C_minimum_cost')
    for p in source.glob('PANEL_C_*.csv'):shutil.copy2(p,FIG/p.name)
    AUDIT['C']=dict(all_curves_and_selected_point_from_frozen_CSV=True,selected_cells=int(selected.S_cells_per_donor),
        selected_depth=float(selected.R_read_pairs_per_cell),native_size=[455,170],no_extra_design_markers=True)

def clinical():
    original_save=plot.plot.save
    def save(fig,name):
        assert name in ['Panel_E_abundance_IFN','Panel_F_IFN_associations']
        # fig.axes retains creation order, which differs from the returned
        # clinical axes' row-major order. Sort by the frozen original positions.
        axes=sorted(fig.axes,key=lambda a:(-a.get_position().y0,a.get_position().x0))
        before=plot.plot.oldplot.teacher.geometry(axes)
        width=440 if name.startswith('Panel_E') else 350
        fig.set_size_inches(width/72,260/72)
        if width==440:
            positions=[(46,149,174,72),(250,149,174,72),(46,33,174,73),(250,33,174,73)]
            for ax,(x,y,w,h) in zip(axes,positions):ax.set_position([x/width,y/260,w/width,h/260])
            for text,x in zip(fig.texts,[133,337]):text.set_position((x/width,248/260))
        else:
            expected=['Pan-IFN score','Pan-IFN score','Monocyte IFN score','Monocyte IFN score']
            assert [a.get_xlabel() for a in axes]==expected
            positions=[(40,148,128,80),(212,148,128,80),(40,46,128,73),(212,46,128,73)]
            for ax,(x,y,w,h) in zip(axes,positions):ax.set_position([x/width,y/260,w/width,h/260])
            for text,x in zip(fig.texts,[104,276]):text.set_position((x/width,248/260))
        after=plot.plot.oldplot.teacher.geometry(axes)
        assert before==after
        AUDIT[name]=dict(before_data_geometry_hash=before,after_data_geometry_hash=after,
            donors_points_violin_paths_regressions_and_estimates_unchanged=True,native_height=260,
            row_major_axis_order_preserved=True,xlabels=[a.get_xlabel() for a in axes])
        original_save(fig,name)
    plot.plot.save=save
    try:plot.plot.clinical_panels()
    finally:plot.plot.save=original_save

def recovery():
    code=inspect.getsource(previous.panel_g)
    replacements={
        'module_y = 48+block*54':'module_y = 48+block*56',
        'module_y+12+index*10':'module_y+12+index*11',
        'fontsize=9.2,va=':'fontsize=9.7,va=',
        'fontsize=9,va=':'fontsize=9.7,va=',
        'fontsize=8.5,ha=':'fontsize=9,ha=',
        'fontsize=8.6)':'fontsize=9.1)',
        'fontsize=8.9)':'fontsize=9.2)',
        'fontsize=8.3)':'fontsize=8.8)',
        'offset+72':'offset+77',
        'offset+115':'offset+123',
        "(72,'Cell type'":"(77,'Cell type'",
        "(115,'Ancestry'":"(123,'Ancestry'",
        '[45,203]':'[45,210]',
        'ncol=2,fontsize=8,':'ncol=2,fontsize=8.5,',
        "fontsize=7.5,labelpad=2":"fontsize=8,labelpad=2"}
    for a,b in replacements.items():
        assert a in code,a;code=code.replace(a,b)
    namespace=dict(vars(previous));namespace.update(FIG=FIG,OUT=OUT)
    exec(compile(code,str(OUT/'source_snapshot/Panel_G_spaced.py'),'exec'),namespace)
    namespace['panel_g']()
    (OUT/'source_snapshot/Panel_G_spaced.py').write_text(code)
    assert sha(FIG/'PANEL_G_DISPLAY_SOURCE.csv')==sha(SOURCE/'figures/PANEL_G_DISPLAY_SOURCE.csv')
    AUDIT['G']=dict(height_preserved=235,row_spacing_old=10,row_spacing_new=11,
        gene_font_old=9,gene_font_new=9.7,all_240_points_and_effects_byte_identical=True)

def compose():
    layout=plot.plot.layout;layout.OUT=FIG;page=layout.Page(800,900)
    placements=[('A_workflow',0,0,800,(800,80)),
        ('B_retention_surfaces',10,85,320,(370,180)),
        ('C_minimum_cost',335,85,455,(455,170)),
        ('D_RNA_comparisons',0,258,800,(800,123)),
        ('E_abundance_IFN',0,386,440,(440,260)),
        ('F_IFN_associations',445,386,350,(350,260)),
        ('G_recovery',0,655,800,(800,235))]
    for name,x,top,width,size in placements:page.place(FIG/f'Panel_{name}.pdf',x,top,width,size)
    for x,y,label in LABELS:page.letter(x,y,label)
    page.tex=[s.replace(r'\fontsize{11}{13}',r'\fontsize{16}{18}') for s in page.tex]
    page.save('Figure_5_SLE_USD_20repeats')
    shutil.copy2(FIG/'Figure_5_SLE_USD_20repeats.png',FIG/'Figure_5_SLE_USD_20repeats_preview.png')
    subprocess.run(['pdftocairo','-png','-r','600','-singlefile',str(FIG/'Figure_5_SLE_USD_20repeats.pdf'),str(FIG/'Figure_5_SLE_USD_20repeats')],check=True)
    audit=dict(page_size_bp=[800,900],placements=page.records,panel_letters=LABELS,layout_only=True,
        data_and_statistics_unchanged=True,panel_order='ABCDEFG')
    (FIG/'COMPOSITION_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    plot.LABELS=LABELS;plot.export_ppt()
    ppt=OUT/'pptx/Figure_5_SLE_multimetric_editable_panels.pptx'
    with ZipFile(ppt) as z:files={n:z.read(n) for n in z.namelist()}
    presentation=ET.fromstring(files['ppt/presentation.xml'])
    presentation.find(f'{{{plot.plot.package.P}}}sldSz').set('cy',str(plot.plot.ppt.emu(900)))
    files['ppt/presentation.xml']=ET.tostring(presentation)
    target=ppt.with_name('Figure_5_SLE_USD_20repeats_editable_panels.pptx')
    with ZipFile(target,'w',ZIP_DEFLATED) as z:
        for name,value in files.items():z.writestr(name,value)
    ppt.unlink()
    audit=json.loads((OUT/'pptx/AUDIT.json').read_text());audit['page_size_bp']=[800,900]
    (OUT/'pptx/AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    shutil.copy2(FIG/'Figure_5_SLE_USD_20repeats.pdf',FIG/'F5_SLE_updated.pdf')

def one_page():
    earlier=ROOT/'scinfodesign/outputs/327_sle_one_page_figure'
    check=OUT/'one_page_check';check.mkdir(exist_ok=True)
    original=(earlier/'Figure_5_76_9p5pt.tex').read_text()
    original=original.replace('{figures/F5_SLE_updated.pdf}','{../figures/F5_SLE_updated.pdf}')
    records=[]
    for name,image in [('full_width',r'width=\linewidth'),('height_78',r'width=\linewidth,height=0.78\textheight,keepaspectratio'),('height_76',r'width=\linewidth,height=0.76\textheight,keepaspectratio')]:
        tex=original.replace(r'width=\linewidth,height=0.76\textheight,keepaspectratio',image)
        (check/(name+'.tex')).write_text(tex)
        r=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error',name+'.tex'],cwd=check,capture_output=True,text=True)
        assert r.returncode==0,r.stdout[-1500:]
        log=(check/(name+'.log')).read_text();info=subprocess.check_output(['pdfinfo',str(check/(name+'.pdf'))],text=True)
        ok='Float too large' not in log and 'Pages:           1' in info
        records.append(dict(variant=name,one_page_without_overflow=ok))
    good=next((r['variant'] for r in records if r['one_page_without_overflow']),None)
    assert good is not None
    shutil.copy2(check/(good+'.pdf'),OUT/'Figure_5_one_page_preview.pdf')
    (OUT/'ONE_PAGE_AUDIT.json').write_text(json.dumps(records,indent=2)+'\n')
    block=(earlier/'Figure_5_one_page_block.tex').read_text()
    image=r'width=\linewidth' if good=='full_width' else ('width=\\linewidth,height='+('0.78' if good=='height_78' else '0.76')+r'\textheight,keepaspectratio')
    block=block.replace(r'width=\linewidth,height=0.76\textheight,keepaspectratio',image)
    (OUT/'Figure_5_one_page_block.tex').write_text(block)

def main():
    if (OUT/'SLE_single_page_layout_package.zip').exists():raise FileExistsError(OUT)
    FIG.mkdir(parents=True,exist_ok=True);(OUT/'source_snapshot').mkdir(exist_ok=True)
    for path in SOURCE.glob('*.csv'):shutil.copy2(path,OUT/path.name)
    for name in ['COST_MODEL_LOCK_USD.json','DISPLAY_METRIC_PLAN.json','CURRENCY_CONVERSION.json']:
        shutil.copy2(SOURCE/name,OUT/name)
    for name in ['B_retention_surfaces','D_RNA_comparisons']:
        shutil.copy2(SOURCE/'figures'/f'Panel_{name}.pdf',FIG/f'Panel_{name}.pdf')
    plot.OUT=OUT;plot.FIG=FIG;plot.plot.OUT=OUT;plot.plot.FIG=FIG;plot.plot.style()
    workflow();minimum_cost();clinical();recovery();compose();one_page()
    for path in SOURCE.glob('*.csv'):assert sha(path)==sha(OUT/path.name)
    AUDIT.update(status='PASS',source=str(SOURCE),page_size_old=[800,1005],page_size_new=[800,900],
        all_result_CSVs_byte_identical=True,model_prices_designs_QC_seeds_or_statistics_changed=False,
        main_PDF_sha256=sha(FIG/'Figure_5_SLE_USD_20repeats.pdf'),main_png_dpi=600,
        ppt_separate_panel_images=7,ppt_editable_letters=7)
    (OUT/'LAYOUT_DATA_AUDIT.json').write_text(json.dumps(AUDIT,indent=2)+'\n')
    (OUT/'README_CN.txt').write_text('本版仅调整图形布局：800×1005改为800×900；A改为较矮的五步流程条；C更宽；E/F压缩外部留白并保留数据；G保留高度且增大字号与行距。\n模型、费用、设计、重复次数、统计量和所有结果CSV均未改变。七个Panel顺序不变，不新增图。\n直接将 figures/F5_SLE_updated.pdf 上传替换论文同名图片。单页排版及9.5pt图注设置见 Figure_5_one_page_block.tex，预览PDF仅用于图页布局。\nPPT含七张独立600dpi图像和七个可编辑字母。\n')
    shutil.copy2(__file__,OUT/Path(__file__).name)
    files=[p for p in OUT.rglob('*') if p.is_file() and p.suffix not in ['.zip','.log','.aux','.out'] and 'one_page_check' not in p.parts]
    (OUT/'DELIVERY_SHA256.json').write_text(json.dumps({str(p.relative_to(OUT)):sha(p) for p in files},indent=2)+'\n')
    with ZipFile(OUT/'SLE_single_page_layout_package.zip','w',ZIP_DEFLATED) as z:
        for p in files:z.write(p,str(p.relative_to(OUT)))
        z.write(OUT/'DELIVERY_SHA256.json','DELIVERY_SHA256.json')
    print('PASS compact layout; frozen result CSVs and clinical data geometry unchanged.',flush=True)

if __name__=='__main__':main()
