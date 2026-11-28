"""Score single-frame plant observations with the E02 audit rules."""
from __future__ import annotations

import importlib
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

trial = importlib.import_module("11_e03_single_frame")
audit = importlib.import_module("261123_e02_test2_review")
WORK = trial.WORK
GT = trial.ROOT / "E03_단일프레임_GT_좌표.txt"
MAIN = trial.cfg.TEST2 / "04_결과표/E02_Test2_잠정판정_원장.json"
AREA = trial.DATA / "04_근거/E03_전일면적_요약.json"
EVIDENCE = WORK / "06_단일프레임_근거"
RESULTS = (audit.CORRECT, audit.WRONG, audit.MISS, audit.HOLD)
EXCLUDED = "원본 판정불가"
COLOR = {
    audit.CORRECT: "#79FFC8", audit.WRONG:"#FF8EAA", audit.MISS:"#FFD075",
    audit.HOLD:"#C2A9FF", EXCLUDED:"#C1CAD7",
}


def gt_coordinates(frames):
    points = {}
    group = ""
    for line in GT.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        match = re.fullmatch(r"([23]-0[1-5]) ([012])",line)
        if match:
            group = f"E03-C{match[1]}_CAM{match[2]}"
            continue
        visit, *tokens = line.split()
        frame = f"{group}_{visit}"
        if frame in points or visit not in "ABC":
            raise ValueError(f"Malformed or duplicate frame: {line}")
        points[frame] = []
        for token in tokens:
            match = re.fullmatch(r"(\??)([tb](?:[1-9]|1[0-2])):(-?\d+),(-?\d+)",token)
            if not match:
                raise ValueError(f"Malformed GT mark: {frame}, {token}")
            flag,label,u,v = match.groups()
            points[frame].append((label,int(u),int(v),flag))
    if set(points) != {row["frame"] for row in frames}:
        raise ValueError("GT review does not cover the 90 prespecified field frames")
    result = {}
    for row in frames:
        name = row["frame"]
        x0,y0,x1,y1 = row["bed_box"]
        scale = (x1-x0)/trial.IMAGE_WIDTH
        obs = []
        for i,(slot,u,v,flag) in enumerate(points[name],1):
            x,y = round(x0+u*scale),round(y0+v*scale)
            if not (0 <= x < row["width"] and 0 <= y < row["height"]):
                raise ValueError(f"Out-of-image GT: {name},{slot},{x},{y}")
            edge = u < 30 or u > 737 or v < 12 or (y1-y)*1.0/scale < 12
            ref = "왼쪽 베드 끝·홀 간격으로 1열부터 세어 물리 슬롯 확인"
            if row["camera"]=="CAM1":
                ref = "오른쪽 베드 끝에서 12열을 확인하고 왼쪽으로 세어 물리 슬롯 확인"
            if row["camera"]=="CAM2":
                ref = "왼쪽 레일·식재구와 원근을 따라 두 행을 각각 계수"
            if flag:
                ref = "왼쪽 경계에서 포기 중심 또는 식재구를 확정하기 어려움"
            obs.append(dict(id=f"P{i:02d}",slot=slot,x=x,y=y,state="uncertain" if flag else "visible",
                            boundary=edge,basis=ref))
        if len({p["slot"] for p in obs}) != len(obs):
            raise ValueError(f"Duplicate physical GT: {name}")
        result[name] = obs
    return result


def main_cycle():
    source = trial.load_json(MAIN)
    included = {int(f["order"]):f for f in source["frames"] if f["abc_complete"]}
    rows = []
    for p in source["observations"]:
        if int(p["order"]) not in included or p["state"] not in {"visible","uncertain"}:
            continue
        label,outcome = p["results"]["C"]
        outcome = outcome if p["state"]=="visible" else EXCLUDED
        assert outcome in (*RESULTS,EXCLUDED)
        obs = dict(p, frame=int(p["order"]), outcome=outcome, assigned=label)
        rows.append(obs)
    assert len(included)==26 and sum(p["state"]=="visible" for p in rows)==304
    assert [sum(p["outcome"]==s for p in rows) for s in RESULTS] == [214,22,58,10]
    return rows, included


def rescale_for_matching(row, obs, candidates):
    x_scale = 2592/row["width"]
    y_scale = 1944/row["height"]
    if x_scale==1 and y_scale==1:
        return obs,candidates
    # Keep the E02 distance threshold in reference-frame pixel units.
    points = [dict(p,x=p["x"]*x_scale,y=p["y"]*y_scale) for p in obs]
    polygons = [dict(c,polygon_xy=(np.asarray(c["polygon_xy"])*[x_scale,y_scale]).tolist()) for c in candidates]
    return points,polygons


def draw_frame(row, obs, found, pred):
    x0,y0,x1,y1 = row["bed_box"]
    pad = round((x1-x0)/20)
    left,top = max(0,x0-pad),max(0,y0-pad)
    right,bottom = min(row["width"],x1+pad),min(row["height"],y1+pad)
    width = 1040
    scale = width/(right-left)
    height = round((bottom-top)*scale)
    with Image.open(trial.DATA/row["raw_copy"]) as raw:
        base = raw.crop((left,top,right,bottom)).resize((width,height),Image.Resampling.LANCZOS)
    width2 = 2*width+56
    board = Image.new("RGB",(width2,height+125),"#F5F8FB")
    x_gt,x_c,y_img = 16,width+40,90
    board.paste(base,(x_gt,y_img))
    board.paste(base,(x_c,y_img))
    draw = ImageDraw.Draw(board)
    draw.text((x_gt,10),f"{row['frame']}   {row['bed']}   {row['datetime']}",font=trial.load_font(26,True),fill="#172A3B")
    draw.text((x_gt,53),"Ground truth from planting holes and rails",font=trial.load_font(22,True),fill="#172A3B")
    draw.text((x_c,53),"C. Physical slot assignment with shared SEG candidates",font=trial.load_font(22,True),fill="#172A3B")

    def pos(pair, offset):
        return offset+(pair[0]-left)*scale, y_img+(pair[1]-top)*scale

    assigned = pred["mappings"]["C"]
    gt_by_seg = {p["seg"]:p for p in obs if p["seg"]}
    overlay = base.copy()
    ink = ImageDraw.Draw(overlay)
    for item in found["candidates"]:
        sid = item["candidate_id"]
        target = gt_by_seg.get(sid)
        j = str(int(sid[1:]))
        bbox = item["bbox_xyxy"]
        if target is None and (bbox[2] <= x0 or bbox[0] >= x1 or bbox[3] <= y0 or bbox[1] >= y1):
            continue
        poly = [((p[0]-left)*scale,(p[1]-top)*scale) for p in item["polygon_xy"]]
        stroke = COLOR[target["outcome"]] if target else "#8695A5"
        ink.line(poly+poly[:1],fill=stroke,width=2 if target else 1)
        cx,cy = item["center_xy"]
        cx,cy = (cx-left)*scale,(cy-top)*scale
        if target is None and j in assigned and 0 <= cx < width and 0 <= cy < height:
            ink.ellipse((cx-4,cy-4,cx+4,cy+4),outline=stroke,width=2)
    board.paste(overlay,(x_c,y_img))
    for p in obs:
        for offset in (x_gt,x_c):
            x,y = pos((p["x"],p["y"]),offset)
            valid = p["state"]=="visible"
            color = ("#7FD9FF" if valid else COLOR[EXCLUDED]) if offset==x_gt else COLOR[p["outcome"]]
            draw.ellipse((x-4,y-4,x+4,y+4),fill=color,outline="#102433",width=1)
            label = p["slot"]+("?" if not valid else "")
            if offset==x_c:
                label = p["slot"]+" · "+(p["assigned"] or ("?" if p["outcome"] in (audit.HOLD,EXCLUDED) else "–"))
            above = p["slot"].startswith("t") and y >= y_img+28
            where = y-12 if above else y+12
            draw.text((max(offset+25,min(offset+width-28,x)),where),label,font=trial.load_font(16,True),
                      anchor="mb" if above else "mt",fill=color,stroke_width=2,stroke_fill="#142433")
    draw.text((x_gt,height+98),"Left  Blue = identified physical slot    Grey = uncertain in raw image",
              font=trial.load_font(14),fill="#314B61")
    draw.text((x_c,height+98),"Right  Green = correct    Pink = wrong    Gold = unassigned    Purple = ambiguous",
              font=trial.load_font(14),fill="#314B61")
    target = EVIDENCE/"01_오버레이"/f"{row['frame']}.jpg"
    target.parent.mkdir(parents=True,exist_ok=True)
    board.save(target,quality=88)


def measure_buckets(rows):
    counts = Counter(point["outcome"] for point in rows)
    n = sum(counts[s] for s in RESULTS)
    return dict(N=n, correct=counts[audit.CORRECT], wrong=counts[audit.WRONG],
                unassigned=counts[audit.MISS], match_hold=counts[audit.HOLD], raw_unknown=counts[EXCLUDED],
                seg_miss=sum(p["outcome"]==audit.MISS and p["match"]==audit.NONE for p in rows),
                assignment_miss=sum(p["outcome"]==audit.MISS and p["match"]!=audit.NONE for p in rows))


def main():
    frames = trial.load_json(WORK/"frames.json")
    gt = gt_coordinates(frames)
    main_rows, main_frames = main_cycle()
    areas = {d["cycle"]:d["all_archive"] for d in trial.load_json(AREA)}
    assert [(areas[i]["anomaly"],areas[i]["N"]) for i in (1,2,3)] == [
        (311,20814),(578,10222),(769,9365)]
    detail, frame_audit = [], []
    for row in tqdm(frames,desc="Scoring and rendering field frames"):
        frame = row["frame"]
        obs = gt[frame]
        found = trial.load_json(WORK/"segments"/f"{frame}.json")
        pred = trial.load_json(WORK/"assignments"/f"{frame}.json")
        points,candidates = rescale_for_matching(row,obs,found["candidates"])
        audit.masks_and_matches(points,candidates,row["camera"])
        lookup = {x["candidate_id"]:x for x in found["candidates"]}
        slot_status = {p["physical_slot"]:p["outcome"] for p in pred["slots"]}
        for point, matched in zip(obs,points,strict=True):
            for flag in ("seg","match","candidates"):
                point[flag] = matched[flag]
            label,outcome = audit.method_result(matched,pred,"C")
            outcome = outcome or EXCLUDED
            if label and not re.fullmatch(r"[tb](?:[1-9]|1[0-2])",label):
                raise ValueError(f"Nonphysical slot name: {label}")
            point.update(assigned=label,outcome=outcome,slot_status=slot_status.get(point["slot"],"NO_ASSIGNABLE_GEOMETRY"))
            selected = lookup.get(point["seg"])
            point["confidence"] = round(selected["confidence"],5) if selected else ""
            detail.append(dict(frame=frame,cycle=row["cycle"],actual_cycle=row["cycle"]+1, camera=row["camera"],
                               bed=row["bed"], date_time=row["datetime"], **point))
        draw_frame(row,obs,found,pred)
        frame_audit.append(dict(row, **measure_buckets(obs), native_qc=pred["geometry_status"],
                                native_record=pred["evidence"],
                                shared_seg_count=len(found["candidates"]), c_assigned_count=len(pred["mappings"]["C"]),
                                native_excluded_slots=len(pred["excluded"]), bright_image=pred["bright_image"],
                                overlay=f"{EVIDENCE.name}/01_오버레이/{frame}.jpg"))
    paper = []
    cameras = []
    for cycle in (1,2,3):
        group = main_rows if cycle==1 else [r for r in detail if r["cycle"]==cycle]
        source_frames = list(main_frames.values()) if cycle==1 else [r for r in frames if r["cycle"]==cycle]
        summary = measure_buckets(group)
        paper.append(dict(cycle=cycle,actual_cycle=cycle+1,frames=len(source_frames),**summary,
                          area_count=areas[cycle]["anomaly"],area_total=areas[cycle]["N"]))
        for cam in trial.CAMERAS:
            subset = [r for r in group if r["camera"]==cam]
            count = sum(f["camera"]==cam for f in source_frames)
            cameras.append(dict(cycle=cycle,actual_cycle=cycle+1,camera=cam,frames=count,**measure_buckets(subset)))
    for row in paper:
        scoped = [r for r in cameras if r["cycle"]==row["cycle"]]
        for key in ("frames","N","correct","wrong","unassigned","match_hold","raw_unknown","seg_miss","assignment_miss"):
            assert sum(r[key] for r in scoped)==row[key], (row,key)
        assert sum(row[k] for k in ("correct","wrong","unassigned","match_hold"))==row["N"]
        print(row)
    trial.put_json(WORK/"e03_scored.json",dict(paper=paper,cameras=cameras,detail=detail,frames=frame_audit,
                    sources=dict(main=str(MAIN),main_sha256=trial.cfg.sig(MAIN),area=str(AREA),area_sha256=trial.cfg.sig(AREA),
                                 gt_sha256=trial.cfg.sig(GT), gt=str(GT),
                                 seg=trial.load_json(WORK/"seg_contract.json"),
                                 assignment=trial.load_json(WORK/"assignment_contract.json"))))
    trial.cfg.write(EVIDENCE/"E03_외부_포기별.csv",detail)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
