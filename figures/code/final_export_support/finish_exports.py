"""Scale a vector master to its paper width, render PNG/TIFF, inspect PDF fonts."""
from pathlib import Path
import argparse, hashlib, json, math
from pypdf import PdfReader, PdfWriter
import pypdfium2 as pdfium
from PIL import Image
from pypdf.generic import ContentStream

def inspect_resources(resources, reader, seen=None):
    """Inspect actual fonts/images, including nested Form XObjects."""
    seen=set() if seen is None else seen
    fonts=[];images=[]
    resources=resources.get_object()
    for name,ind in resources.get('/Font',{}).items():
        f=ind.get_object();desc=f.get('/FontDescriptor');children=f.get('/DescendantFonts')
        if not desc and children:desc=children[0].get_object().get('/FontDescriptor')
        embedded=bool(desc and any(x in desc.get_object() for x in ['/FontFile','/FontFile2','/FontFile3']))
        outlines=False
        if f.get('/Subtype')=='/Type3':
            procs=f.get('/CharProcs',{}).get_object()
            # Chromium emits the live UI font glyphs as vector paths in Type 3 fonts.
            outlines=bool(procs) and all(k in f for k in ['/FontMatrix','/Encoding'])
            for proc in procs.values():
                ops=ContentStream(proc,reader).operations
                outlines=outlines and not any(op in [b'Do',b'INLINE IMAGE',b'BI'] for _,op in ops)
        fonts.append(dict(name=str(f.get('/BaseFont',name)),subtype=str(f.get('/Subtype')),
                          embedded=embedded,vector_glyphs=outlines))
    for name,ind in resources.get('/XObject',{}).items():
        obj=ind.get_object();key=id(obj)
        if key in seen:continue
        seen.add(key)
        if obj.get('/Subtype')=='/Image':
            images.append(dict(name=str(name),width=int(obj['/Width']),height=int(obj['/Height'])))
        elif obj.get('/Resources'):
            nested,nimages=inspect_resources(obj['/Resources'],reader,seen)
            fonts.extend(nested);images.extend(nimages)
    return fonts,images

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--record',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);a=p.parse_args()
    r=json.loads(a.record.read_text(encoding='utf-8'))
    root=a.output_root;images=root/'final_figures';pdfs=root/'final_pdf';previews=root/'verification'
    for d in [images,pdfs,previews]:d.mkdir(parents=True,exist_ok=True)
    reader=PdfReader(r['export']['design_pdf']);assert len(reader.pages)==1
    page=reader.pages[0];scale=(r['width_mm']/25.4*72)/float(page.mediabox.width)
    page.scale_by(scale)
    finalpdf=pdfs/(r['stem']+'.pdf');w=PdfWriter();w.add_page(page);w.add_metadata({'/Title':r['stem']});w.write(finalpdf)
    resources=page['/Resources'].get_object()
    fonts,native_images=inspect_resources(resources,reader)
    assert all(f['embedded'] or f['vector_glyphs'] for f in fonts),fonts
    pdf=pdfium.PdfDocument(finalpdf);pagepdf=pdf[0]
    raster_dpi=r['dpi']
    if r['kind']=='photo' and r.get('extra',{}).get('native_pixels'):
        # An already adequate photograph/3D render needs no resampling.
        with Image.open(r['reference']) as source:bitmap=source.convert('RGB')
        raster_dpi=bitmap.width/(r['width_mm']/25.4)
        assert raster_dpi>=r['dpi']
    else:bitmap=pagepdf.render(scale=r['dpi']/72).to_pil().convert('RGB')
    png=images/(r['stem']+'.png');bitmap.save(png,dpi=(raster_dpi,raster_dpi),compress_level=6)
    tiff=images/(r['stem']+'.tif');bitmap.save(tiff,dpi=(raster_dpi,raster_dpi),compression='tiff_lzw')
    preview=pagepdf.render(scale=150/72).to_pil().convert('RGB');preview.save(previews/(r['stem']+'_preview.png'))
    r.update(status='EXPORTED_REQUIRES_VISUAL_REVIEW',pdf=str(finalpdf),png=str(png),tiff=str(tiff),
        final_pixels=list(bitmap.size),raster_dpi=raster_dpi,paper_size_mm=[float(page.mediabox.width)/72*25.4,float(page.mediabox.height)/72*25.4],
        fonts=fonts,pdf_has_raster_images=bool(native_images),native_images=native_images,
        pdf_sha256=sha(finalpdf),png_sha256=sha(png))
    a.record.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:r[k] for k in ['number','status','final_pixels','paper_size_mm','fonts']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
