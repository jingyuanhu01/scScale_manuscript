"""Export the approved figure as an unaltered, full-slide image in PowerPoint."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'scinfodesign/outputs/303_sle_updated_PA/Figure_5_SLE_updated_PanelA.pdf'
OUT = ROOT/'scinfodesign/outputs/304_sle_identical_pptx'
P = 'http://schemas.openxmlformats.org/presentationml/2006/main'
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
REL = 'http://schemas.openxmlformats.org/package/2006/relationships'

def rels(items):
    return '<Relationships xmlns="'+REL+'">'+''.join(
        f'<Relationship Id="{key}" Type="{R}/{kind}" Target="{target}"/>'
        for key,kind,target in items)+'</Relationships>'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    subprocess.run(['pdftocairo','-png','-r','300','-singlefile',str(SOURCE),str(OUT/'SLE_exact_300dpi')],check=True)
    image=(OUT/'SLE_exact_300dpi.png').read_bytes()
    w,h=800*12700,912*12700
    group='<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
    ns=f'xmlns:p="{P}" xmlns:a="{A}" xmlns:r="{R}"'
    cmap='<p:clrMap accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" bg1="lt1" bg2="lt2" folHlink="folHlink" hlink="hlink" tx1="dk1" tx2="dk2"/>'
    picture=f'<p:pic><p:nvPicPr><p:cNvPr id="2" name="Approved SLE figure — unchanged"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rId2"/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
    types={'/ppt/presentation.xml':'presentationml.presentation.main','/ppt/slides/slide1.xml':'presentationml.slide','/ppt/slideMasters/slideMaster1.xml':'presentationml.slideMaster','/ppt/slideLayouts/slideLayout1.xml':'presentationml.slideLayout'}
    content='<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'+''.join(f'<Override PartName="{name}" ContentType="application/vnd.openxmlformats-officedocument.{kind}+xml"/>' for name,kind in types.items())+'</Types>'
    files={
        '[Content_Types].xml':content,
        '_rels/.rels':rels([('rId1','officeDocument','ppt/presentation.xml')]),
        'ppt/presentation.xml':f'<p:presentation {ns}><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst><p:sldIdLst><p:sldId id="256" r:id="rId2"/></p:sldIdLst><p:sldSz cx="{w}" cy="{h}" type="custom"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>',
        'ppt/_rels/presentation.xml.rels':rels([('rId1','slideMaster','slideMasters/slideMaster1.xml'),('rId2','slide','slides/slide1.xml')]),
        'ppt/slides/slide1.xml':f'<p:sld {ns}><p:cSld><p:spTree>{group}{picture}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>',
        'ppt/slides/_rels/slide1.xml.rels':rels([('rId1','slideLayout','../slideLayouts/slideLayout1.xml'),('rId2','image','../media/image1.png')]),
        'ppt/slideMasters/slideMaster1.xml':f'<p:sldMaster {ns}><p:cSld><p:spTree>{group}</p:spTree></p:cSld>{cmap}<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>',
        'ppt/slideMasters/_rels/slideMaster1.xml.rels':rels([('rId1','slideLayout','../slideLayouts/slideLayout1.xml')]),
        'ppt/slideLayouts/slideLayout1.xml':f'<p:sldLayout {ns} type="blank" preserve="1"><p:cSld name="Blank"><p:spTree>{group}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>',
        'ppt/slideLayouts/_rels/slideLayout1.xml.rels':rels([('rId1','slideMaster','../slideMasters/slideMaster1.xml')]),
    }
    target=OUT/'Figure_5_SLE_identical.pptx'
    with ZipFile(target,'w',ZIP_DEFLATED) as z:
        for name,xml in files.items():
            ET.fromstring(xml)
            z.writestr(name,'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'+xml)
        z.writestr('ppt/media/image1.png',image)
    with ZipFile(target) as z:
        assert z.testzip() is None
        assert z.read('ppt/media/image1.png')==image
    (OUT/'AUDIT.json').write_text(json.dumps(dict(source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),slide_size_bp=[800,912],render_dpi=300,embedded_image_identical=True,mode='One full-slide image; no content or layout edits; not individually editable.'),indent=2)+'\n')
    print(target)

if __name__=='__main__':main()
