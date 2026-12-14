#!/usr/bin/env python3
"""Place approved E/F/G vectors; preserve the existing A–D/H PDF verbatim.

E is reflowed to 2x2 by affine transformations of its supplied curve paths.
Only axes, labels and legends are typeset anew. No scientific values are fit,
simulated or recalculated. F/G retain the supplied graphic geometry.
"""
import copy
import ctypes as C
import hashlib
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'CASE2_EFG_LATEST_20260921_PACKAGE'
BASE = ROOT / 'scinfodesign/outputs/192_two_case_module_heatmap_v9'
OUT = ROOT / 'scinfodesign/outputs/193_two_case_EFG_latest'
STEM = 'Figure_Case1_SLE_Case2_K562_EFG_20260921'
NS = 'http://www.w3.org/2000/svg'
XLINK = 'http://www.w3.org/1999/xlink'
ET.register_namespace('', NS)
ET.register_namespace('xlink', XLINK)
def el(tag, **a):
    return ET.Element('{'+NS+'}'+tag, {k.replace('_','-'):str(v) for k,v in a.items()})
def label(parent, x, y, text, size=7, anchor='start', weight='normal', rotate=None):
    node=el('text', x=x, y=y, fill='#182230', font_family='DejaVu Sans',
            font_size=size, font_weight=weight, text_anchor=anchor)
    if rotate is not None: node.set('transform', f'rotate({rotate} {x} {y})')
    node.text=text; parent.append(node)
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def prefixed(root, prefix):
    root=copy.deepcopy(root)
    ids={n.get('id'):prefix+n.get('id') for n in root.iter() if n.get('id')}
    for node in root.iter():
        for key,value in list(node.attrib.items()):
            if key=='id': node.set(key,ids[value])
            else:
                value=re.sub(r'url\(#([^)]*)\)',lambda m:'url(#'+ids.get(m[1],m[1])+')',value)
                if value.startswith('#') and value[1:] in ids: value='#'+ids[value[1:]]
                node.set(key,value)
    return root

def make_e():
    source=ET.parse(PACKAGE/'Panel_E/Panel_E.svg').getroot()
    out=el('svg',width='335pt',height='177pt',viewBox='0 0 335 177',version='1.1')
    out.append(el('rect',width=335,height=177,fill='white'))
    # Preserve clip paths and all curve definitions exactly as supplied.
    for defs in source.findall('./{'+NS+'}defs'): out.append(copy.deepcopy(defs))
    label(out,19,15,'E   Protein complexes',10.5,weight='bold')
    label(out,7,101,'Gene-pair density',7,anchor='middle',rotate=-90)
    label(out,182,175,'Correlation of profiles',7,anchor='middle')
    check=[]
    for i,budget in enumerate([10,30,50,70]):
        ax=source.find('.//*[@id="axes_%s"]'%(i+1))
        patch=next(n for n in ax if n.get('id','').startswith('patch_'))
        nums=[float(v) for v in re.findall(r'-?\d+(?:\.\d+)?',patch[0].get('d'))]
        xs,ys=nums[::2],nums[1::2]
        xmin,xmax,ymin,ymax=min(xs),max(xs),min(ys),max(ys)
        x,y=20+173*(i%2),35+76*(i//2)
        w,h=137,45
        plot=el('g',transform=f'translate({x} {y}) scale({w/(xmax-xmin)} {h/(ymax-ymin)}) translate({-xmin} {-ymin})')
        paths=[]
        for n in ax:
            if n.get('id','').startswith(('PolyCollection_','line2d_')):
                plot.append(copy.deepcopy(n)); paths.append(ET.tostring(n))
        assert len(paths)==6, 'Expected two fills and four density curves'
        out.append(plot)
        check.append({'budget':budget,'unchanged_curve_groups':6,
                      'source_curve_sha256':hashlib.sha256(b''.join(paths)).hexdigest()})
        out.append(el('path',d=f'M{x} {y} V{y+h} H{x+w}',fill='none',stroke='#222',stroke_width=.55))
        for value in [-1,0,1]:
            tx=x+(value+1.02)/2.04*w
            out.append(el('path',d=f'M{tx} {y+h} v2',stroke='#222',stroke_width=.5))
            label(out,tx,y+h+8,str(value),6,anchor='middle')
        label(out,x+w/2,y-5,f'{budget}% Budget',8,anchor='middle',weight='bold')
        for j,(text,color) in enumerate([('All pairs','#aaaaaa'),('CORUM pairs','#df7f00'),('Full data','#555555')]):
            ly=y+7+j*6.5
            if j<2: out.append(el('rect',x=x+4,y=ly-4,width=7,height=4,fill=color))
            else: out.append(el('path',d=f'M{x+4} {ly-2} h7',stroke=color,stroke_width=.8,stroke_dasharray='2,1.3'))
            label(out,x+14,ly,text,5.5)
    ET.ElementTree(out).write(OUT/'Panel_E_reflow.svg',encoding='utf-8',xml_declaration=True)
    return out,check

def svg_pdf(svg,pdf,w,h):
    """Use installed librsvg/cairo, with no package installation."""
    r=C.CDLL('librsvg-2.so.2'); c=C.CDLL('libcairo.so.2'); g=C.CDLL('libgobject-2.0.so.0')
    r.rsvg_handle_new_from_file.argtypes=[C.c_char_p,C.c_void_p]; r.rsvg_handle_new_from_file.restype=C.c_void_p
    r.rsvg_handle_set_dpi.argtypes=[C.c_void_p,C.c_double]
    class Rect(C.Structure): _fields_=[('x',C.c_double),('y',C.c_double),('width',C.c_double),('height',C.c_double)]
    r.rsvg_handle_render_document.argtypes=[C.c_void_p,C.c_void_p,C.POINTER(Rect),C.c_void_p]
    c.cairo_pdf_surface_create.argtypes=[C.c_char_p,C.c_double,C.c_double]; c.cairo_pdf_surface_create.restype=C.c_void_p
    c.cairo_create.argtypes=[C.c_void_p]; c.cairo_create.restype=C.c_void_p
    for name in ['cairo_destroy','cairo_surface_finish','cairo_surface_destroy']: getattr(c,name).argtypes=[C.c_void_p]
    g.g_object_unref.argtypes=[C.c_void_p]
    handle=r.rsvg_handle_new_from_file(str(svg).encode(),None); assert handle
    r.rsvg_handle_set_dpi(handle,72)
    surf=c.cairo_pdf_surface_create(str(pdf).encode(),w,h); cr=c.cairo_create(surf)
    assert r.rsvg_handle_render_document(handle,cr,C.byref(Rect(0,0,w,h)),None)
    c.cairo_destroy(cr); c.cairo_surface_finish(surf); c.cairo_surface_destroy(surf); g.g_object_unref(handle)

def main():
    OUT.mkdir(exist_ok=True)
    manifest=json.loads((PACKAGE/'MANIFEST.json').read_text())
    for item in manifest['files']: assert digest(PACKAGE/item['archive_path'])==item['sha256']
    basepdf=BASE/'Figure_Case1_SLE_Case2_K562_v11.pdf'
    basehash=digest(basepdf)
    e,echecks=make_e()
    svg_pdf(OUT/'Panel_E_reflow.svg',OUT/'Panel_E_reflow.pdf',335,177)
    # Coordinates are PDF bp; origin at upper left. Masks do not touch A–D/H.
    masks=[(425,555,365,177),(40,732,760,384)]
    # (file, x, y, width, crop bounds in top-origin source bp).
    placements=[(OUT/'Panel_E_reflow.pdf',425,555,335,None),
                (PACKAGE/'Panel_F/Panel_F.pdf',70,737,685,(0,32,1080,296)),
                (PACKAGE/'Panel_G/Panel_G.pdf',87,925,650,None)]
    fletter=el('svg',width='20pt',height='20pt',viewBox='0 0 20 20')
    label(fletter,0,12,'F',10.5,weight='bold')
    ET.ElementTree(fletter).write(OUT/'Panel_F_letter.svg',encoding='utf-8',xml_declaration=True)
    svg_pdf(OUT/'Panel_F_letter.svg',OUT/'Panel_F_letter.pdf',20,20)
    placements.append((OUT/'Panel_F_letter.pdf',79.56,732,20,None))
    commands=[r'\documentclass{article}',r'\usepackage{graphicx,xcolor}',
              r'\usepackage[paperwidth=1224bp,paperheight=1116bp,margin=0bp]{geometry}',
              r'\pagestyle{empty}\setlength{\parindent}{0pt}',
              r'\begin{document}\setlength{\unitlength}{1bp}',
              r'\noindent\begin{picture}(1224,1116)',
              r'\put(0,-0.013){\includegraphics{\detokenize{'+str(basepdf)+'}}}']
    for x,y,w,h in masks: commands.append(r'\put('+f'{x},{1116-y-h}'+r'){\color{white}\rule{'+f'{w}bp'+'}{'+f'{h}bp'+'}}')
    root=ET.parse(BASE/'Figure_Case1_SLE_Case2_K562_v11.svg').getroot()
    for x,y,w,h in masks: root.append(el('rect',x=x,y=y,width=w,height=h,fill='white'))
    for idx,(pdf,x,y,w,crop) in enumerate(placements):
        svg=pdf.with_suffix('.svg'); child=ET.parse(svg).getroot()
        vb=[float(v) for v in child.get('viewBox').split()]
        # PDF bbox differs by <0.04 bp from SVG tight bbox for E/G exports.
        info=subprocess.check_output(['pdfinfo',str(pdf)],text=True)
        pw,ph=map(float,re.search(r'Page size:\s+([\d.]+) x ([\d.]+)',info).groups())
        opts=f'width={w}bp'
        if crop:
            cx,cy,cw,ch=crop; h=w*ch/cw
            opts+=f',trim={cx}bp {ph-cy-ch}bp {pw-cx-cw}bp {cy}bp,clip'
            view=crop
        else:
            h=w*ph/pw; view=vb
        commands.append(r'\put('+f'{x:.8f},{1116-y-h:.8f}'+r'){\includegraphics['+opts+r']{\detokenize{'+str(pdf)+'}}}')
        child=prefixed(child,f'new_{idx}_')
        child.set('x',str(x)); child.set('y',str(y)); child.set('width',str(w)); child.set('height',str(h))
        child.set('viewBox',' '.join(map(str,view))); child.set('overflow','hidden')
        root.append(child)
    commands += [r'\end{picture}\end{document}']
    (OUT/(STEM+'.tex')).write_text('\n'.join(commands))
    ET.ElementTree(root).write(OUT/(STEM+'.svg'),encoding='utf-8',xml_declaration=True)
    subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error',STEM+'.tex'],cwd=OUT,check=True,stdout=subprocess.DEVNULL)
    for dpi,name in [(100,'preview'),(300,STEM)]:
        subprocess.run(['pdftoppm','-r',str(dpi),'-singlefile','-png',str(OUT/(STEM+'.pdf')),str(OUT/name)],check=True)
    subprocess.run(['pdftoppm','-r','100','-singlefile','-png',str(basepdf),str(OUT/'verification_base')],check=True)
    before=np.asarray(Image.open(OUT/'verification_base.png').convert('RGB'))
    after=np.asarray(Image.open(OUT/'preview.png').convert('RGB'))
    outside=np.ones(before.shape[:2],dtype=bool)
    for x,y,w,h in masks:
        outside[int(y*100/72)-2:int((y+h)*100/72)+3,
                int(x*100/72)-2:int((x+w)*100/72)+3]=False
    changed=int(np.count_nonzero(np.any(before!=after,axis=2)&outside))
    assert changed==0, 'Original A–D/H rendering must be pixel-identical'
    caption=('Experimental design and biological preservation in two single-cell studies. '
      'Case 1, SLE disease: minimum-budget design (A), biological effects (B), and paired disease effects (C). '
      'Case 2, K562 Perturb-seq: optimal designs (D), CORUM relationships (E), module co-clustering (F), and UPR/ISR responses (G). '
      'E–G show 10%, 30%, 50%, and 70% budgets, using computational repeat 1. Dashed curves in E are pair-matched Full references. '
      'In F, upper and lower triangles show Full and Budget co-clustering for four selected modules; blue marks same-cluster pairs and coral lost grouping. '
      'F does not measure correlation strength or exclude additional, undisplayed cluster members. '
      'In G, open/filled highlights denote Full/Budget scores; daggers mark unavailable budget scores (AARS and HSPA5 at 10%). '
      'D retains its previously supplied 30%, 50%, and 70% designs. Budget percentages are not cell fractions. '
      'Case 1 is retrospective on 256 donors including pilot donors.\n')
    previous=(BASE/'CAPTION.txt').read_text()
    caption+=previous[previous.index('H shows'):]
    (OUT/'CAPTION.txt').write_text(caption)
    assert digest(basepdf)==basehash
    audit={'status':'PASS_VECTOR_COMPOSITION','source_manifest':manifest,'base_pdf_sha256':basehash,
       'unchanged_panels':['A','B','C','D','H'],'replacement_panels':['E','F','G'],
       'E_reflow':'2x2; original six curve/fill groups per subplot; legends upper left',
       'E_curve_checks':echecks,'F':'approved v6 co-clustering; not old Integrator correlations',
       'G':'approved v2; unavailable scores not imputed','white_mask_rectangles_top_origin_bp':masks,
       'analysis_rerun':False,'verification_scope':'artifact hashes and faithful vector layout; not independent validation of upstream calculations'}
    audit['outside_replacement_pixel_test']={'dpi':100,'compared_pixels':int(outside.sum()),'changed_pixels':changed}
    (OUT/'RENDER_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    (OUT/Path(__file__).name).write_text(Path(__file__).read_text())
    print(OUT)

if __name__=='__main__': main()
