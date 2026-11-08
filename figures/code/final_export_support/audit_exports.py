"""Verify finished figure files and preserve a compact publication audit."""
from pathlib import Path
import argparse,csv,hashlib,json,sys
from PIL import Image
from pypdf import PdfReader
from finish_exports import inspect_resources

EXPECTED=[str(i) for i in range(1,12)]+['S'+str(i) for i in range(1,12)]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--work-root',type=Path,required=True)
    p.add_argument('--visual-review-complete',action='store_true',help='Use only after individually reviewing this run against the retained figures.')
    a=p.parse_args()
    root=a.work_root;out=root/'verification';out.mkdir(exist_ok=True)
    records=[];rows=[];photo_rows=[]
    for number in EXPECTED:
        path=root/number/'export_record.json';r=json.loads(path.read_text(encoding='utf-8'))
        assert r['number']==number and sha(r['reference'])==r['reference_sha256']
        if 'source_script' in r:assert sha(r['source_script'])==r['source_script_sha256']
        pdf=PdfReader(r['pdf']);assert len(pdf.pages)==1
        fonts,images=inspect_resources(pdf.pages[0]['/Resources'],pdf)
        assert all(f['embedded'] or f['vector_glyphs'] for f in fonts)
        assert not any(x['xgrid_visible'] or x['ygrid_visible'] for x in r['export'].get('axes',[]))
        if r['kind']=='line':assert not images,('Raster image in line artwork',number,images)
        for fmt in ['png','tiff']:
            with Image.open(r[fmt]) as im:
                assert list(im.size)==r['final_pixels']
                assert min(im.info['dpi'])>=r['dpi']-.1
        assert abs(float(pdf.pages[0].mediabox.width)/72*25.4-r['width_mm'])<.001
        r.update(fonts=fonts,native_images=images,pdf_has_raster_images=bool(images),
                 status='VERIFIED_FILE_PROPERTIES',visual_review_complete=a.visual_review_complete,
                 tiff_sha256=sha(r['tiff']))
        path.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
        records.append(r)
        rows.append(dict(number=number,stem=r['stem'],width_mm=r['width_mm'],height_mm=r['paper_size_mm'][1],
                         artwork=r['kind'],minimum_dpi=r['dpi'],raster_dpi=r.get('raster_dpi',r['dpi']),
                         width_px=r['final_pixels'][0],height_px=r['final_pixels'][1],
                         fonts_embedded_or_outlined=True,pdf_raster_image_count=len(images),visual_review_complete=a.visual_review_complete,
                         before_sha256=r['reference_sha256'],png_sha256=sha(r['png']),pdf_sha256=sha(r['pdf'])))
    by={r['number']:r for r in records}
    r=by['5'];meta=json.loads((root/'5/Figure 5.json').read_text(encoding='utf-8'))
    assert r['width_mm']==100.0
    for i,(entry,axis) in enumerate(zip(meta['photos'],r['export']['axes'])):
        w,h=entry['native_size'];mm=axis['position'][2]*r['width_mm'];ppi=max(w,h)/(mm/25.4)
        assert ppi>=300
        photo_rows.append(dict(figure='5',panel=str(i+1),path=meta['source_pptx']+'!'+entry['media'],
                               native_width_px=w,native_height_px=h,placed_axis_width_mm=mm,
                               native_ppi=ppi,photographic_300ppi_met=True))
    # These photographic audits use actual native crop pixels, not raster-export DPI.
    for number,filename,key in [('6','Figure 6.json','examples'),('8','Figure 8_mm2 ver.json','photos'),
                               ('S10','FigS10_mm2 ver.json','photos'),('S11','FigS11_mm2 ver.json','photos')]:
        data=json.loads((root/number/filename).read_text(encoding='utf-8'));r=by[number]
        axes=r['export']['axes'] if number=='6' else r['export']['axes'][-3:]
        for i,(entry,axis) in enumerate(zip(data[key],axes)):
            with Image.open(entry['path']) as im:w,h=im.size
            # All four compositions use square black photo axes, preserving crop aspect.
            side=max(w,h)*(1.02 if number=='8' else 1)
            mm=axis['position'][2]*r['width_mm'];ppi=side/(mm/25.4)
            photo_rows.append(dict(figure=number,panel=entry.get('panel',chr(99+i)),path=entry['path'],
                                   native_width_px=w,native_height_px=h,placed_axis_width_mm=mm,
                                   native_ppi=ppi,photographic_300ppi_met=ppi>=300))
    r=by['S3']
    with (root/'S3/FigS3_case_selection.csv').open(encoding='utf-8-sig',newline='') as f:
        for entry,axis in zip(csv.DictReader(f),r['export']['axes']):
            mm=axis['position'][2]*r['width_mm'];ppi=int(entry['Native_width_px'])/(mm/25.4)
            photo_rows.append(dict(figure='S3',panel=entry['Panel'],path=entry['Original_path'],
                                   native_width_px=int(entry['Native_width_px']),native_height_px=int(entry['Native_height_px']),
                                   placed_axis_width_mm=mm,native_ppi=ppi,photographic_300ppi_met=ppi>=300))
    s9folder=root/'S9_live'
    if not s9folder.exists():s9folder=root/'S9_v4'
    s9=json.loads((s9folder/'FigS9.json').read_text(encoding='utf-8'))
    assert s9['before']['chartPaths']==s9['after']['chartPaths']
    assert s9['after']['weight']=='138.7 g' and s9['after']['stage']=='2 / 4'
    assert s9['after']['harvest']=='Not harvest-eligible' and s9['after']['ec']=='2.3 mS/cm'
    assert not s9['after']['remainingCm']
    assert 'Perimeter (px)' in by['7']['export']['text']
    assert 'Mean brightness' in by['S1']['export']['text']
    assert 'Baseline CNN' in ''.join(by['S8']['export']['text'])
    assert ['13.13','8.80','7.37','6.88','4.82','4.19','4.01','3.95','2.51','2.45','1.54','1.15','0.88']==by['10']['export']['text'][:13]
    for name,data in [('figure_manifest.csv',rows),('native_photo_resolution.csv',photo_rows)]:
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    report=dict(status='PASS',figures=len(records),visual_review_complete=a.visual_review_complete,excluded={},
                scope='Presentation and export only. No training or performance re-evaluation. Figure 4 replays one frozen example and verifies the 20 saved assignments.',
                caveats=['Raster canvas DPI does not increase the native detail of retained crop photographs.',
                         'See native_photo_resolution.csv for photo panels below 300 native ppi.',
                         'Figure S9 uses embedded vector glyph paths (Type 3) for the live UI fonts.',
                         'Figure S9 live interface chart grid retained as part of the existing UI. General plot grids removed.',
                         'Figure 1 is the retained raster 3D render, not reconstructed CAD/vector artwork.'],
                records=records)
    (out/'final_export_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(status='PASS',figures=len(records),photographic_panels_below_300ppi=[f"{x['figure']}({x['panel']})={x['native_ppi']:.0f}" for x in photo_rows if not x['photographic_300ppi_met']]),ensure_ascii=False))
if __name__=='__main__':main()
