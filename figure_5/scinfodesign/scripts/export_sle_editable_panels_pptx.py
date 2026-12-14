"""Approved layout: six independent high-resolution pictures and editable letters."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
from PIL import Image
import export_identical_sle_pptx as package

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'scinfodesign/outputs/303_sle_updated_PA'
OUT=ROOT/'scinfodesign/outputs/305_sle_editable_panels_pptx'
TEMPLATE=ROOT/'scinfodesign/outputs/304_sle_identical_pptx/Figure_5_SLE_identical.pptx'

def emu(x):return round(x*12700)

def picture(i,letter,r):
    return f'''<p:pic><p:nvPicPr><p:cNvPr id="{i+2}" name="Panel {letter} — independent high-resolution image"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rId{i+2}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr><a:xfrm><a:off x="{emu(r['x'])}" y="{emu(r['top'])}"/><a:ext cx="{emu(r['width'])}" cy="{emu(r['height'])}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'''

def textbox(i,x,baseline,letter):
    # Zero-inset text boxes, 16 pt Helvetica-compatible bold; baseline at the original label.
    return f'''<p:sp><p:nvSpPr><p:cNvPr id="{i+8}" name="Editable panel label {letter}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(baseline-14.48)}"/><a:ext cx="{emu(28)}" cy="{emu(22)}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr><p:txBody><a:bodyPr wrap="none" lIns="0" tIns="0" rIns="0" bIns="0" anchor="t"><a:noAutofit/></a:bodyPr><a:lstStyle/><a:p><a:pPr marL="0" marR="0" indent="0" algn="l"><a:lnSpc><a:spcPts val="1800"/></a:lnSpc><a:spcBef><a:spcPts val="0"/></a:spcBef><a:spcAft><a:spcPts val="0"/></a:spcAft></a:pPr><a:r><a:rPr lang="en-US" sz="1600" b="1"><a:solidFill><a:srgbClr val="000000"/></a:solidFill><a:latin typeface="Arial"/><a:ea typeface="Arial"/><a:cs typeface="Arial"/></a:rPr><a:t>{letter}</a:t></a:r><a:endParaRPr lang="en-US" sz="1600"/></a:p></p:txBody></p:sp>'''

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    audit=json.loads((SOURCE/'AUDIT.json').read_text())
    media=[]
    records=[]
    for i,r in enumerate(audit['placements']):
        letter='ABCDEF'[i]
        src=Path(r['source'])
        dest=OUT/f'Panel_{letter}.png'
        if src.suffix.lower()=='.png':shutil.copy2(src,dest)
        else:
            subprocess.run(['pdftocairo','-png','-r','600','-singlefile',str(src),str(dest.with_suffix(''))],check=True)
        media.append(dest.read_bytes())
        with Image.open(dest) as im: size=im.size
        records.append(dict(panel=letter,source=str(src),pixel_size=size,placement=r,
                            image_sha256=hashlib.sha256(media[-1]).hexdigest()))
    with ZipFile(TEMPLATE) as z:
        files={n:z.read(n) for n in z.namelist() if not n.startswith('ppt/media/')}
    root=ET.fromstring(files['ppt/slides/slide1.xml'])
    group=''.join(ET.tostring(child,encoding='unicode') for child in list(root.find(f'{{{package.P}}}cSld/{{{package.P}}}spTree'))[:2])
    ns=f'xmlns:p="{package.P}" xmlns:a="{package.A}" xmlns:r="{package.R}"'
    shapes=''.join(picture(i,'ABCDEF'[i],r) for i,r in enumerate(audit['placements']))
    labels=[(20,20,'A'),(20,197,'B'),(444,197,'C'),(20,394,'D'),(465,394,'E'),(20,719,'F')]
    shapes+=''.join(textbox(i,x,y,letter) for i,(x,y,letter) in enumerate(labels))
    slide=f'<p:sld {ns}><p:cSld><p:spTree>{group}{shapes}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'
    ET.fromstring(slide)
    files['ppt/slides/slide1.xml']=slide.encode()
    files['ppt/slides/_rels/slide1.xml.rels']=package.rels(
        [('rId1','slideLayout','../slideLayouts/slideLayout1.xml')]+
        [(f'rId{i+2}','image',f'../media/panel_{i+1}.png') for i in range(6)]).encode()
    files['ppt/presentation.xml']=files['ppt/presentation.xml'].replace(b'<p:presentation ',b'<p:presentation autoCompressPictures="0" ')
    target=OUT/'Figure_5_SLE_editable_panels.pptx'
    with ZipFile(target,'w',ZIP_DEFLATED) as z:
        for name,data in files.items():z.writestr(name,data)
        for i,data in enumerate(media):z.writestr(f'ppt/media/panel_{i+1}.png',data)
    with ZipFile(target) as z:
        assert z.testzip() is None
        tree=ET.fromstring(z.read('ppt/slides/slide1.xml'))
        assert len(tree.findall(f'.//{{{package.P}}}pic'))==6
        assert len(tree.findall(f'.//{{{package.P}}}sp'))==6
        for i,data in enumerate(media):assert z.read(f'ppt/media/panel_{i+1}.png')==data
    # A composition preview from the exact component images, not a flattened PPT object.
    scale=3
    canvas=Image.new('RGB',(800*scale,912*scale),'white')
    for r,rec in zip(audit['placements'],records):
        with Image.open(OUT/f"Panel_{rec['panel']}.png") as im:
            im=im.convert('RGB').resize((round(r['width']*scale),round(r['height']*scale)),Image.Resampling.LANCZOS)
            canvas.paste(im,(round(r['x']*scale),round(r['top']*scale)))
    # The preview excludes editable letters to make their separation explicit.
    canvas.save(OUT/'Panel_placement_preview_without_labels.png')
    (OUT/'AUDIT.json').write_text(json.dumps(dict(source=str(SOURCE),slide_size_bp=[800,912],
        independent_images=6,editable_textboxes=6,pdf_panel_render_dpi=600,
        raster_A_original_preserved=True,other_panel_content_unchanged=True,panels=records),indent=2)+'\n')
    print(target)

if __name__=='__main__':main()
