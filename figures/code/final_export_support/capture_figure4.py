"""Recover the retained Figure 4 overlay as vector drawing commands.

Only the single original example is replayed with its SHA-verified frozen model.
No training, threshold changes, performance evaluation or production pipeline.
The saved original assignment CSV is checked before exporting the drawing.
"""
from pathlib import Path
import importlib.util,json,sys,hashlib,csv,os
import cv2
import numpy as np

ROOT=Path(r'D:\Googledrive\양상추 분류모델\practice code_for github\figures')
OUT=Path(os.environ.get('FIGURE_FINAL_WORK',Path(__file__).resolve().parents[1]/'work'))/'4'
ARCHIVE=Path(r'D:\Googledrive\newfolder\양상추사진\양상추_테라웨이브\전처리,모델 성능개선\260820_0826_1.상추이름 매칭통일_개선\2. cam2_test\preview_3_image')
sys.dont_write_bytecode=True

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source=ROOT/'code/Figure_04.py'
    spec=importlib.util.spec_from_file_location('figure4_original',source)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    draw_original=mod.draw_overlay
    commands=[]
    originals={n:getattr(cv2,n) for n in ['line','polylines','rectangle','circle','putText']}
    def record(name,args):
        if name=='line':
            commands.append(dict(kind='line',points=[list(args[1]),list(args[2])],color=list(args[3]),thickness=args[4] if len(args)>4 else 1))
        elif name=='polylines':
            commands.append(dict(kind='polylines',points=[np.asarray(v).reshape(-1,2).tolist() for v in args[1]],closed=bool(args[2]),color=list(args[3]),thickness=args[4] if len(args)>4 else 1))
        elif name=='rectangle':
            commands.append(dict(kind='rectangle',points=[list(args[1]),list(args[2])],color=list(args[3]),thickness=args[4] if len(args)>4 else 1))
        elif name=='circle':
            commands.append(dict(kind='circle',center=list(args[1]),radius=args[2],color=list(args[3]),thickness=args[4] if len(args)>4 else 1))
        elif name=='putText':
            text,org,font,scale,color=args[1:6];thickness=args[6] if len(args)>6 else 1
            (w,h),baseline=cv2.getTextSize(text,font,scale,thickness)
            factor=8;pad=4
            mask=np.zeros(((h+baseline+2*pad)*factor,(w+2*pad)*factor),np.uint8)
            originals['putText'](mask,text,(pad*factor,(h+pad)*factor),font,scale*factor,255,thickness*factor,cv2.LINE_8)
            contours,_=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
            paths=[(c.reshape(-1,2).astype(float)/factor+np.asarray([org[0]-pad,org[1]-h-pad])).tolist() for c in contours if len(c)>2]
            commands.append(dict(kind='text_outline',text=text,paths=paths,color=list(color)))
    def wrap(name):
        def fn(*args,**kwargs):record(name,args);return originals[name](*args,**kwargs)
        return fn
    def draw(image,rail,front_y,top,bottom,slots,segments,fit):
        image_name=fit.image_name
        expected=list(csv.DictReader((ARCHIVE/'cam2_movable_board_slots_codex.csv').open(encoding='utf-8-sig')))
        expected={r['slot_name']:r for r in expected if r['image_name']==image_name}
        assert len(expected)==len(slots)==20
        for slot in slots:
            r=expected[slot.slot_name]
            assert r['status']==slot.status
            assert (int(r['seg_id']) if r['seg_id'] else None)==slot.seg_id
            if slot.bbox is not None:assert [int(x) for x in r['bbox'].split(',')]==list(slot.bbox)
        assert fit.seg_count==12 and fit.assigned==12 and fit.merge_review==0 and fit.qc=='OK'
        ok,encoded=cv2.imencode('.png',image);assert ok
        (OUT/'original_roi.png').write_bytes(encoded.tobytes())
        for name in originals:setattr(cv2,name,wrap(name))
        try:result=draw_original(image,rail,front_y,top,bottom,slots,segments,fit)
        finally:
            for name,fn in originals.items():setattr(cv2,name,fn)
        payload=dict(image_name=image_name,width=image.shape[1],height=image.shape[0]+66,header_height=66,
            raw_image=str(OUT/'original_roi.png'),commands=commands,
            source_script=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            model_sha256=mod.BASE.sha256_file(mod.BASE.MODEL_PATH),saved_assignments_verified=True,
            inference='Replay of the single frozen original example, with all saved segment assignments and boxes verified')
        (OUT/'vector_commands.json').write_text(json.dumps(payload,ensure_ascii=False),encoding='utf-8')
        return result
    mod.draw_overlay=draw
    sys.argv=[str(source),'--output-dir',str(OUT)]
    mod.main()
    print('VECTOR_COMMANDS_CAPTURED',len(commands),flush=True)

if __name__=='__main__':main()
