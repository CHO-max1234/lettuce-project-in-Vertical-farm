"""Replay field-cycle C assignment with archived physical geometry and shared candidates."""
from __future__ import annotations

import csv
import importlib
import importlib.util
import os
import sqlite3
import sys
import zlib
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

trial = importlib.import_module("11_e03_single_frame")
ARCH = trial.cfg.ARCH
SOURCE2 = ARCH / "3작기 실증 적용/2. 전처리"
SOURCE3 = ARCH / "4작기 실증 적용"
CYCLE2 = SOURCE2 / "4. 자리배치"
CYCLE3 = SOURCE3 / "4. 자리배치와 bbox"
CODE = trial.ROOT.parents[3] / "practice code_for github"
FINAL2 = CODE / "validation_cycle2(260508_260620)/preprocessing"
FINAL3 = CODE / "validation_cycle3(260723_260826)/preprocessing"


def import_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def frame_key(row):
    return row["camera"].lower(), row["new_key"]


def subset(path, selected):
    records = defaultdict(list)
    for row in trial.cfg.rows(path):
        key = frame_key(row)
        if key in selected:
            records[key].append(row)
    if set(records) != selected or any(len(rows) != 1 for rows in records.values()):
        raise ValueError(f"Missing or ambiguous field retention rows in {path}: {selected-set(records)}")
    return {key: rows[0] for key, rows in records.items()}


def connect(path):
    db = sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1", uri=True)
    db.execute("PRAGMA query_only=ON")
    return db


def cycle_two(db, row):
    entries = db.execute("SELECT bbox_json FROM slots WHERE frame_id=? ORDER BY record_id", (row["frame_id"],))
    slots = [trial.json.loads(value) for value, in entries]
    source = SOURCE2 / "3. 밝기보정과 scale" / row["camera"] / row["date_folder"] / row["image_name"]
    return slots, source


def cycle_three(db, row, current):
    payload, = db.execute("SELECT payload FROM frames WHERE frame_id=?", (row["frame_id"],)).fetchone()
    archived = trial.json.loads(zlib.decompress(payload))
    if archived["frame"]["frame_id"] != row["frame_id"]:
        raise ValueError(f"Layout provenance mismatch: {row['frame_id']}")
    return current.adapt_anchors(archived["frame"], archived["slot"]), archived["frame"]


def common_candidates(row, image, found):
    x0, y0, x1, y1 = row["bed_box"]
    candidates = []
    for item in found["candidates"]:
        x, y = item["center_xy"]
        if not (x0 <= x < x1 and y0 <= y < y1):
            continue
        contour = np.round(np.asarray(item["polygon_xy"])-[x0,y0]).astype(np.int32)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [contour], 1)
        if not mask.any():
            continue
        a,b,c,d = cv2.boundingRect(mask)
        candidates.append(dict(mask=mask.astype(bool), cx=x-x0, cy=y-y0, conf=item["confidence"],
                               index=int(item["candidate_id"][1:]), box=[a,b,a+c,b+d],
                               origin="whole", prediction_box=[0,0,x1-x0,y1-y0]))
    return candidates


def replay_frame(row, meta, slots, image_path, excluded, selector, guard=None):
    x0, y0, x1, y1 = row["bed_box"]
    if trial.cfg.sig(image_path) != meta["source_sha256"]:
        raise ValueError(f"Brightness-corrected input digest differs: {image_path}")
    image = trial.read_image(image_path)
    if image.shape[:2] != (y1-y0,x1-x0) or image.shape[:2] != (int(meta["source_height"]), int(meta["source_width"])):
        raise ValueError(f"BED geometry and brightness-corrected input differ: {row['frame'], image.shape, row['bed_box']}")
    found = trial.load_json(trial.WORK/"segments"/f"{row['frame']}.json")
    candidates = common_candidates(row, image, found)
    chosen = selector.select_frame(slots, image, candidates, {})
    if guard:
        guard(slots, image, chosen)
    all_decisions = {**excluded, **chosen}
    outputs = {}
    status = []
    for slot in slots:
        decision = chosen[slot["record_id"]]
        mask = decision.get("mask")
        candidate_id = decision.get("candidate_id", "")
        name = slot["physical_slot"]
        anchor = [float(slot["eval_anchor_x"])+x0, float(slot["eval_anchor_y"])+y0]
        outcome = decision["status"]
        status.append(dict(physical_slot=name, anchor_xy=anchor, outcome=outcome,
                           candidate=candidate_id, reasons=decision.get("reasons", [])))
        if mask is not None and mask.any():
            source, j = candidate_id.split(":")
            if source != "whole" or j in outputs:
                raise ValueError(f"Ambiguous selected candidate for {row['frame']}: {candidate_id}")
            outputs[j] = [name,name,outcome]
    return dict(frame=row["frame"], mappings={"C":outputs}, evidence=meta["frame_id"],
                bright_image=str(image_path), geometry_status=meta.get("geometry_status",meta.get("status","")),
                excluded={k:v["status"] for k,v in all_decisions.items() if k in excluded}, slots=status)


def main():
    csv.field_size_limit(64 * 1024 * 1024)
    frames = trial.load_json(trial.WORK/"frames.json")
    manifest2 = CYCLE2 / "frame_manifest.csv"
    pointer3 = trial.load_json(CYCLE3/"LAYOUT_CURRENT.json")
    manifest3 = Path(pointer3["frame_manifest"])
    index2 = subset(manifest2, {frame_key(row) for row in frames if row["cycle"]==2})
    index3 = subset(manifest3, {frame_key(row) for row in frames if row["cycle"]==3})
    layout2 = CYCLE2 / "_whole_run/state.sqlite3"
    layout3 = Path(pointer3["state_database"])
    sys.dont_write_bytecode = True
    os.environ["LETTUCE_S4_SOURCE_ROOT"] = str(SOURCE3)
    os.environ["LETTUCE_S4_PREPROCESS_ROOT"] = str(SOURCE3)
    legacy_selector = import_source("e03_operational_mask_selection", FINAL2/"mask_selection.py")
    current = import_source("e03_operational_plant_selection", FINAL3/"plant_selection.py")
    if trial.cfg.sig(Path(current.SELECTOR.__file__)) != trial.cfg.sig(Path(legacy_selector.__file__)):
        raise ValueError("The field cycles do not use identical base target selection")
    with closing(connect(layout2)) as db2, closing(connect(layout3)) as db3:
        for row in tqdm(frames, desc="Assigning shared SEG with archived physical layout"):
            name = row["frame"]
            if row["cycle"]==2:
                meta = index2[frame_key(row)]
                registered, source = cycle_two(db2, meta)
                # A non-geometric slot cannot own a candidate.
                slots = [r for r in registered if r["cell_geometry_ready"] and min(r["cell_width"], r["cell_height"]) > 0]
                excluded = {r["record_id"]:{"status":"INVALID_CELL_GEOMETRY"} for r in registered if r not in slots}
                result = replay_frame(row, meta, slots, source, excluded, legacy_selector)
            else:
                meta = index3[frame_key(row)]
                (slots, excluded), geom = cycle_three(db3, meta, current)
                if geom["raw_crop_bbox"] != row["bed_box"]:
                    raise ValueError(f"Native CAM layout and template registration disagree: {name}")
                result = replay_frame(row, meta, slots, Path(geom["source_path"]), excluded,
                                      current.SELECTOR, current.reject_hole_like_masks)
            if not result["slots"] and not result["excluded"] and int(meta["slot_count"]) != 0:
                raise ValueError(f"Lost physical geometry: {name}")
            trial.put_json(trial.WORK/"assignments"/f"{name}.json", result)
    trial.put_json(trial.WORK/"assignment_contract.json", {
        "archived_geometry": [str(layout2),str(layout3)], "geometry_manifests": [str(manifest2),str(manifest3)],
        "native_selector": str(legacy_selector.__file__),
        "native_selector_sha256": trial.cfg.sig(Path(legacy_selector.__file__)),
        "actual4_anchor_and_hole_guard": str(current.__file__),
        "actual4_anchor_and_hole_guard_sha256": trial.cfg.sig(Path(current.__file__)),
        "method": "Replay shared E02 SEG candidate polygons through each cycle's operational physical-slot ownership using pre-existing registration. No added local detection."})
    print("Prepared assignment maps for all", len(frames), "field validation frames.")


if __name__=="__main__":
    main()
