"""Export retained photographs and the verified vector overlay without upscaling artwork."""
from pathlib import Path
import hashlib,io,json,os,subprocess,sys
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader,PdfWriter
from pypdf.generic import DecodedStreamObject,NameObject
from docx import Document
from lxml import etree

ROOT=Path(r'D:\Googledrive\양상추 분류모델\practice code_for github\figures')
WORK=Path(os.environ.get('FIGURE_FINAL_WORK',Path(__file__).resolve().parents[1]/'work'))
MAIN=Path(r'D:\Googledrive\양상추 분류모델\관련논문\261114_양상추 프로젝트 논문 작성 초안_eng2.docx')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def remove_unused_default_font(p):
    r=PdfReader(io.BytesIO(p.read_bytes()));page=r.pages[0]
    data=page.get_contents().get_data()
    data=data.replace(b'BT /F1 12 Tf 14.4 TL ET',b'')
    stream=DecodedStreamObject();stream.set_data(data);page[NameObject('/Contents')]=stream
    fonts=page['/Resources'].get('/Font',{}).get_object()
    if '/F1' in fonts and b'/F1 ' not in data:del fonts['/F1']
    w=PdfWriter();w.add_page(page);w.write(p)

def finish(number,stem,pdf,width,kind,reference,extra=None):
    out=WORK/number;out.mkdir(parents=True,exist_ok=True)
    with Image.open(reference) as im:sz=list(im.size)
    record=dict(number=number,stem=stem,reference=str(reference),reference_sha256=sha(reference),reference_pixels=sz,
        width_mm=width,kind=kind,dpi=1000 if kind=='line' else (300 if kind=='photo' else 500),
        export=dict(design_pdf=str(pdf)),status='DESIGN_EXPORTED',extra=extra or {})
    path=out/'export_record.json';path.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    subprocess.run([sys.executable,str(Path(__file__).with_name('finish_exports.py')),'--record',str(path),'--output-root',str(WORK)],check=True)

def figure1():
    ref=ROOT/'before/Figure 1.png';out=WORK/'1';out.mkdir(exist_ok=True)
    with Image.open(ref) as im:w,h=im.size
    pdf=out/'Figure 1_design.pdf';c=canvas.Canvas(str(pdf),pagesize=(w,h));c.drawImage(ImageReader(str(ref)),0,0,w,h,mask='auto');c.showPage();c.save();remove_unused_default_font(pdf)
    finish('1','Figure 1',pdf,159.2,'photo',ref,dict(native_pixels=[w,h],native_ppi_at_paper_width=w/(159.2/25.4),source='Retained original 3D-render image; no enlargement or invented detail'))

def figure3():
    d=Document(MAIN);idx=next(i for i,p in enumerate(d.paragraphs) if p.text.startswith('Figure 3.'));para=d.paragraphs[idx-1]
    group=next(e for e in para._p.iter() if etree.QName(e).localname=='wgp')
    ns={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','pic':'http://schemas.openxmlformats.org/drawingml/2006/picture','wps':'http://schemas.microsoft.com/office/word/2010/wordprocessingShape','w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    # Group coordinates and white label boxes are retained from the manuscript.
    properties=next(e for e in group if etree.QName(e).localname=='grpSpPr')
    ext=properties.find('a:xfrm/a:ext',ns)
    W,H=int(ext.get('cx'))/12700,int(ext.get('cy'))/12700
    out=WORK/'3';out.mkdir(exist_ok=True);pdf=out/'Figure 3_design.pdf'
    pdfmetrics.registerFont(TTFont('Figure-Times-Bold',r'C:\Windows\Fonts\timesbd.ttf'))
    c=canvas.Canvas(str(pdf),pagesize=(W,H));photos=[]
    for i,pic in enumerate(group.findall('pic:pic',ns)):
        xfrm=pic.find('pic:spPr/a:xfrm',ns);off=xfrm.find('a:off',ns);ex=xfrm.find('a:ext',ns)
        x,y,w,h=[int(q)/12700 for q in [off.get('x'),off.get('y'),ex.get('cx'),ex.get('cy')]]
        source=ROOT/f'before/Figure 3_{chr(65+i)}.jpg'
        c.drawImage(ImageReader(str(source)),x,H-y-h,w,h)
        with Image.open(source) as im:native=im.size
        photos.append(dict(path=str(source),sha256=sha(source),native_pixels=native,placed_width_mm=w/72*25.4,native_ppi=native[0]/(w/72)))
    labels=[]
    for shape in group.findall('wps:wsp',ns):
        tx=shape.find('wps:txbx/w:txbxContent',ns)
        if tx is None:continue
        text=''.join(t.text or '' for t in tx.findall('.//w:t',ns));xfrm=shape.find('wps:spPr/a:xfrm',ns);off=xfrm.find('a:off',ns);ex=xfrm.find('a:ext',ns)
        x,y,w,h=[int(q)/12700 for q in [off.get('x'),off.get('y'),ex.get('cx'),ex.get('cy')]]
        c.setFillColorRGB(1,1,1);c.rect(x,H-y-h,w,h,fill=1,stroke=0)
        c.setFillColorRGB(0,0,0);c.setFont('Figure-Times-Bold',11);c.drawString(x+7.2,H-y-3.6-11,text)
        labels.append(text)
    c.showPage();c.save();remove_unused_default_font(pdf)
    finish('3','Figure 3',pdf,W/72*25.4,'mixed',ROOT/'before/Figure 3_A.jpg',dict(source_composition=str(MAIN),photos=photos,labels=labels))

def figure4():
    out=WORK/'4';d=json.loads((out/'vector_commands.json').read_text(encoding='utf-8'));W,H=d['width'],d['height'];pdf=out/'Figure 4_design.pdf'
    c=canvas.Canvas(str(pdf),pagesize=(W,H));c.setFillColorRGB(0,0,0);c.rect(0,0,W,H,fill=1,stroke=0)
    c.drawImage(ImageReader(d['raw_image']),0,0,W,H-d['header_height'])
    # Original OpenCV drawing primitives are now PDF paths. Hershey glyphs are outlined.
    c.setLineCap(1);c.setLineJoin(1)
    clip=c.beginPath();clip.rect(0,0,W,H);c.clipPath(clip,stroke=0,fill=0)
    for cmd in d['commands']:
        b,g,r=cmd['color'];c.setStrokeColorRGB(r/255,g/255,b/255);c.setFillColorRGB(r/255,g/255,b/255)
        thick=cmd.get('thickness',1);c.setLineWidth(max(1,thick))
        k=cmd['kind']
        if k=='line':
            (x,y),(xx,yy)=cmd['points'];c.line(x,H-y,xx,H-yy)
        elif k=='rectangle':
            (x,y),(xx,yy)=cmd['points'];c.rect(min(x,xx),H-max(y,yy),abs(xx-x),abs(yy-y),fill=int(thick<0),stroke=int(thick>=0))
        elif k=='circle':
            x,y=cmd['center'];c.circle(x,H-y,cmd['radius'],fill=int(thick<0),stroke=int(thick>=0))
        elif k in ['polylines','text_outline']:
            paths=cmd['paths'] if k=='text_outline' else cmd['points'];p=c.beginPath()
            for poly in paths:
                if not poly:continue
                p.moveTo(poly[0][0],H-poly[0][1])
                for x,y in poly[1:]:p.lineTo(x,H-y)
                if k=='text_outline' or cmd.get('closed'):p.close()
            c.drawPath(p,stroke=int(k!='text_outline'),fill=int(k=='text_outline'),fillMode=0)
    c.showPage();c.save();remove_unused_default_font(pdf)
    finish('4','Figure 4',pdf,159.2,'mixed',ROOT/'before/Figure 4.jpg',dict(saved_assignments_verified=d['saved_assignments_verified'],glyphs='Original Hershey glyphs outlined as vector paths',model_sha256=d['model_sha256'],raw_photo_native_ppi=W/(159.2/25.4)))

def finish_external():
    finish('2','Figure 2',WORK/'2/Figure 2_design.pdf',159.2,'line',ROOT/'before/Figure 2.png',dict(source=str(ROOT/'figures2_v2.drawio'),engine='Official diagrams.net viewer, local rendering'))
    live=WORK/'S9_live/FigS9_design.pdf'
    if not live.exists():live=WORK/'S9_v4/FigS9_design.pdf'
    finish('S9','FigS9',live,159.2,'mixed',ROOT/'before/FigS9.png',dict(source='Retained live local website DOM/SVG',presentation_change='Harvest-eligible terminology; lowercase panel labels retained'))

if __name__=='__main__':
    figure1();figure3();figure4();finish_external()
