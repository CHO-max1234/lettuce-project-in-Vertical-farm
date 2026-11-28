"""Audit physical-slot assignment on the sampled field-cycle frames."""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
cfg = importlib.import_module("01_collect_e03")
DATA = cfg.TRACK / "261122_E3_Codex"
WORK = ROOT / "_work/single_frame"
MANIFEST = DATA / "04_근거/E03_원본_BED_명세.csv"
IMAGE_WIDTH = 768
BANNER = 52
CAMERAS = ("CAM0", "CAM1", "CAM2")
CAMERA_Y_BAND = {"CAM0": (560, 1210), "CAM1": (390, 1075), "CAM2": (965, 1395)}


def put_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
    temporary.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_image(path, grayscale=False):
    mode = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img = cv2.imdecode(np.fromfile(path, np.uint8), mode)
    if img is None:
        raise OSError(f"Cannot read: {path}")
    return img


def frame_id(row):
    return f"{row['pair']}_{row['visit']}"


def fit_archive(row):
    raw_path = DATA / row["raw_copy"]
    bed_path = DATA / row["bed_copy"]
    for path, checksum in [(raw_path, row["raw_sha256"]), (bed_path, row["bed_sha256"])]:
        if cfg.sig(path) != checksum:
            raise ValueError(f"Source mismatch: {path}")
    raw = read_image(raw_path, grayscale=True)
    bed = read_image(bed_path, grayscale=True)
    score, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(raw, bed, cv2.TM_CCOEFF_NORMED))[1::2]
    if score < 0.99:
        raise ValueError(f"Could not register archive crop: {row['bed_copy']}, {score}")
    height, width = raw.shape
    h, w = bed.shape
    return dict(row, frame=frame_id(row), cycle=int(row["cycle"]), width=width, height=height,
                bed_box=[x, y, x+w, y+h], registration=score)


def calibrated_bands(frames):
    """Derive one fixed band per camera and cycle, using only archived bed extents."""
    groups = defaultdict(list)
    for row in frames:
        groups[row["cycle"], row["camera"]].append(row)
    for (_, camera), group in groups.items():
        sizes = {(row["width"], row["height"]) for row in group}
        if len(sizes) != 1 or len(group) != 15:
            raise ValueError((camera, sizes, len(group)))
        width, height = sizes.pop()
        initial = [round(bound*height/1944) for bound in CAMERA_Y_BAND[camera]]
        upper = min(row["bed_box"][1] for row in group)
        lower = max(row["bed_box"][3] for row in group)
        if initial[0] > upper or initial[1] < lower:
            midpoint = (upper+lower)/2
            half = max((initial[1]-initial[0])/2, (lower-upper)/2 + round(20*height/1944))
            initial = [max(0, round(midpoint-half)), min(height, round(midpoint+half))]
        for row in group:
            row["seg_box"] = [0, initial[0], width, initial[1]]


def load_font(size, bold=False):
    path = Path("C:/Windows/Fonts") / ("segoeuib.ttf" if bold else "segoeui.ttf")
    return ImageFont.truetype(str(path), size)


def ruler(canvas, bounds, point):
    draw = ImageDraw.Draw(canvas)
    x, y = point
    w, h = bounds
    dark = "#233D54"
    font = load_font(11)
    for xi in range(0, w, 50):
        draw.line((x+xi, y-6, x+xi, y-1), fill=dark, width=1)
        draw.text((x+xi, y-7), str(xi), fill=dark, font=font, anchor="ms")
    for yi in range(0, h, 20):
        draw.line((x-5, y+yi, x, y+yi), fill=dark, width=1)
        draw.text((x-7, y+yi), str(yi), fill=dark, font=font, anchor="rm")


def make_gt_sheet(rows):
    panels = []
    for row in sorted(rows, key=lambda r:r["visit"]):
        with Image.open(DATA/row["bed_copy"]) as original:
            panel = original.resize((IMAGE_WIDTH, round(original.height*IMAGE_WIDTH/original.width)), Image.Resampling.LANCZOS)
        panels.append((row, panel))
    canvas = Image.new("RGB", (IMAGE_WIDTH+48, sum(panel.height+BANNER for _, panel in panels)+12), "#f4f7fa")
    y = BANNER
    for row, panel in panels:
        draw = ImageDraw.Draw(canvas)
        context = f"{row['frame']}  {row['bed']}  {row['datetime']}  {panel.height} px"
        origin = 38, y
        draw.text((38, y-44), context, font=load_font(18, True), fill="#183348")
        canvas.paste(panel, origin)
        ruler(canvas, panel.size, origin)
        y += panel.height+BANNER
    path = WORK / "raw_rulers" / f"{rows[0]['pair']}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def prepare():
    manifest = [row for row in cfg.rows(MANIFEST) if row["cycle"] in {"2", "3"}]
    assert len({frame_id(row) for row in manifest}) == len(manifest) == 90
    frames = [fit_archive(row) for row in tqdm(manifest, desc="Registering archived BED crops")]
    calibrated_bands(frames)
    put_json(WORK / "frames.json", frames)
    groups = defaultdict(list)
    for row in frames:
        groups[row["pair"]].append(row)
    for rows in groups.values():
        make_gt_sheet(rows)
    print(f"Prepared {len(frames)} raw frames and {len(groups)} review sheets.")

def context_sheets():
    groups = defaultdict(list)
    for row in load_json(WORK/"frames.json"):
        groups[row["pair"]].append(row)
    output = WORK / "raw_context"
    output.mkdir(exist_ok=True)
    for pair, group in groups.items():
        panels = []
        for row in sorted(group, key=lambda r:r["visit"]):
            x0,y0,x1,y1 = row["bed_box"]
            scale = IMAGE_WIDTH/(x1-x0)
            pad = round(42/scale)
            box = max(0,x0-pad),max(0,y0-pad),min(row["width"],x1+pad),min(row["height"],y1+pad)
            with Image.open(DATA/row["raw_copy"]) as raw:
                section = raw.crop(box)
                panel = section.resize((round(section.width*scale),round(section.height*scale)),
                                       Image.Resampling.LANCZOS)
            origin = round((x0-box[0])*scale),round((y0-box[1])*scale)
            panels.append((row,panel,origin,round((y1-y0)*scale)))
        canvas = Image.new("RGB",(IMAGE_WIDTH+152,sum(i[1].height+BANNER for i in panels)+12),"#f4f7fa")
        draw = ImageDraw.Draw(canvas)
        y = BANNER
        thin = load_font(11)
        for row,panel,(dx,dy),height in panels:
            left = 82
            canvas.paste(panel,(left-dx,y))
            draw.text((left,y-44),f"{row['frame']}  {row['bed']}  {row['datetime']}  RAW",
                      font=load_font(18,True),fill="#183348")
            for xi in range(0, IMAGE_WIDTH, 50):
                draw.text((left+xi,y-7),str(xi),fill="#233D54",font=thin,anchor="ms")
            for yi in range(-40, height+41, 20):
                if not 0 <= yi+dy < panel.height:
                    continue
                at = y+dy+yi
                draw.text((32,at),str(yi),fill="#233D54",font=thin,anchor="rm")
            for yf in (y+dy,y+dy+height):
                for xi in range(0, IMAGE_WIDTH, 16):
                    draw.line((left+xi,yf,left+xi+7,yf),fill="#E4ECFA",width=1)
            y += panel.height+BANNER
        canvas.save(output/f"{pair}.jpg",quality=91)


def predict():
    import torch
    import ultralytics

    common = importlib.import_module("261121_e02_run_common_seg")
    sys.path.insert(0, str(common.DEFAULT_CYCLE/"preprocessing/_support/cam01"))
    detector = importlib.import_module("plant_segmentation")
    weight = detector.LETTUCE_SEG_MODEL_PATH
    checksum = common.digest(weight)
    assert checksum == common.MODEL_SHA256 == detector.LETTUCE_SEG_SHA256.lower()
    torch.set_num_threads(5)
    model = detector.load_lettuce_seg_model()
    bands = {}
    for row in tqdm(load_json(WORK/"frames.json"), desc="Common SEG, same E02 checkpoint"):
        path = WORK / "segments" / f"{row['frame']}.json"
        box = row["seg_box"]
        bands[f"{row['cycle']} {row['camera']}"] = box
        if path.exists():
            cached = load_json(path)
            if (cached["raw_sha256"], cached["model_sha256"], cached["roi"]) != (row["raw_sha256"], checksum, box):
                raise ValueError(f"Stale inference record: {path}")
            continue
        img = read_image(DATA / row["raw_copy"])
        x0, y0, x1, y1 = box
        found = detector.predict_lettuce_segments(model, img[y0:y1, x0:x1])
        found.sort(key=lambda item: (item["cx"], item["cy"], item["seg_id"]))
        candidates = []
        for index, item in enumerate(found, 1):
            xmin, ymin, xmax, ymax = item["bbox"]
            candidates.append({
                "candidate_id": f"S{index:02d}", "detector_index": item["seg_id"],
                "confidence": item["conf"], "class_id": item["cls"],
                "center_xy": [item["cx"]+x0,item["cy"]+y0],
                "bbox_xyxy": [xmin+x0,ymin+y0,xmax+x0,ymax+y0],
                "polygon_xy": np.round(item["polygon"]+[x0,y0],3).tolist(),
            })
        put_json(path, dict(frame=row["frame"], roi=box, model_sha256=checksum, weight=str(weight), raw_sha256=row["raw_sha256"], candidates=candidates))
    put_json(WORK/"seg_contract.json", dict(model=str(weight), model_sha256=checksum,
               model_source=detector.__file__, model_source_sha256=cfg.sig(Path(detector.__file__)),
               imgsz=detector.SEG_IMGSZ, conf=detector.SEG_CONF, iou=detector.SEG_IOU,
               min_area=detector.SEG_MIN_AREA, retina_masks=True, bands=bands,
               torch=torch.__version__, ultralytics=ultralytics.__version__, device=str(model.device)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare","predict","context"))
    {"prepare":prepare, "predict":predict, "context":context_sheets}[parser.parse_args().stage]()


if __name__ == "__main__":
    main()
