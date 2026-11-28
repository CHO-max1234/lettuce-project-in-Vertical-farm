"""Render the Bed45 tracking comparison as a paper-ready three-by-three figure."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

EVIDENCE_DIR = Path(__file__).resolve().parents[1] / "data" / "tracking" / "bed45"
PANEL_WIDTH = 1440
INK = "#172530"
GRID = "#FFB437"
HOLE = "#FFE477"
REFERENCE_COLORS = {"yellow": "#FFF06B", "pink": "#FF9BD0"}
PRIOR = "#61CCFF"
SEGMENT = "#64FFB3"
OCCLUDED = "#FFD48A"
OUTSIDE = "#D5DADF"
LINE = "#AEDFFE"
OLD_ROI = "#E7F0F7"


@dataclass(frozen=True)
class CameraRow:
    name: str
    raw: Image.Image
    view: tuple[int, int, int, int]
    grid_box: list
    grid_start: int
    historical_slots: dict
    historical_holes: dict
    historical_endpoint: list
    final_slots: dict
    final_rail: list


def verify_raw(record):
    raw_path = EVIDENCE_DIR / record["raw_path"]
    if hashlib.sha256(raw_path.read_bytes()).hexdigest() != record["raw_sha256"]:
        raise ValueError(f"Raw frame hash mismatch: {raw_path.name}")
    with Image.open(raw_path) as source:
        return source.convert("RGB")


def read_rows():
    cam0 = json.loads((EVIDENCE_DIR / "Bed45_CAM0_0412_three_stage_evidence.json").read_text(encoding="utf-8"))
    others = json.loads((EVIDENCE_DIR / "Bed45_CAM1_CAM2_three_stage_evidence.json").read_text(encoding="utf-8"))
    cam1, cam2 = others["cam1"], others["cam2"]
    if any(cam1["final"][f"{prefix}{col}"]["visibility"] != "OCCLUDED"
           for prefix in "tb" for col in (11, 12)):
        raise ValueError("CAM1 occluded slots do not match the saved geometry")
    x, y, w, h = cam0["historical"]["roi"]
    cam0_box = [[x, y], [x+w, y], [x+w, y+h], [x, y+h]]
    return [
        CameraRow("CAM0", verify_raw(cam0), (355, 570, 2592, 1210), cam0_box, 1,
                  cam0["historical"]["assigned"], cam0["historical"]["anchors"], [],
                  {row["slot"]: row for row in cam0["paper"]["slots"]}, []),
        CameraRow("CAM1", verify_raw(cam1), (0, 395, 2485, 1090), cam1["final_box"], 7,
                  cam1["old"]["slots"], {}, cam1["old"]["endpoint"], cam1["final"], []),
        CameraRow("CAM2", verify_raw(cam2), (0, 875, 2592, 1400), cam2["old"]["legacy_box"], 1,
                  cam2["old"]["slots"], cam2["old"]["anchors"], [], cam2["final"], cam2["rail"]),
    ]


def font(size, bold=False):
    name = "arialbd.ttf" if bold else "arial.ttf"
    return ImageFont.truetype(str(Path("C:/Windows/Fonts") / name), size)


def original_to_panel(view, height):
    x0, y0, x1, y1 = view
    return lambda pt: ((pt[0] - x0) * PANEL_WIDTH / (x1 - x0),
                       (pt[1] - y0) * height / (y1 - y0))


def label(draw, pixel, value, color, dy=0):
    x, y = pixel
    label_font = font(44, True)
    box = draw.textbbox((0, 0), value, font=label_font, stroke_width=4)
    half_width = (box[2] - box[0]) / 2 + 3
    x = max(half_width, min(PANEL_WIDTH - half_width, x))
    draw.text((x, y + dy), value, fill=color, font=label_font, anchor="mm",
              stroke_width=4, stroke_fill="#0C1820")


def draw_grid(panel, pixel, box, first_number):
    draw = ImageDraw.Draw(panel)
    tl, tr, br, bl = map(np.array, box)

    def at(u, v):
        return (tl + u*(tr-tl))*(1-v) + (bl + u*(br-bl))*v

    for index in range(7):
        u = index / 6
        draw.line([pixel(at(u, v)) for v in (0, 1)], fill=GRID, width=5)
    for index in range(3):
        v = index / 2
        draw.line([pixel(at(u, v)) for u in (0, 1)], fill=GRID, width=5)
    for row, prefix in enumerate("tb"):
        for col in range(6):
            center = at((col + .5) / 6, (row + .5) / 2)
            label(draw, pixel(center), f"{prefix}{first_number + col}", GRID)


def draw_slots(panel, pixel, slots, anchor_names, reference_color):
    draw = ImageDraw.Draw(panel)
    for name, slot in slots.items():
        if slot["prior"] is None:
            continue
        x, y = pixel(slot["prior"])
        if not (-10 <= x <= PANEL_WIDTH + 10 and 0 <= y <= panel.height):
            continue
        color = {"OCCLUDED": OCCLUDED, "OUT_OF_FOV": OUTSIDE}.get(slot.get("visibility"), PRIOR)
        if name in anchor_names:
            color = reference_color
        segment = slot["seg"]
        if segment is not None:
            sx, sy = pixel(segment)
            draw.line(((x, y), (sx, sy)), fill=SEGMENT, width=3)
            draw.ellipse((sx-9, sy-9, sx+9, sy+9), fill=SEGMENT, outline=INK, width=3)
        draw.ellipse((x-11, y-11, x+11, y+11), outline=color, width=5)
        label(draw, pixel(segment) if segment else (x, y), name,
              color if name in anchor_names or segment is None else SEGMENT,
              -31 if name.startswith("t") else 33)


def draw_archived(panel, row, pixel):
    draw = ImageDraw.Draw(panel)
    if row.name == "CAM0":
        boundary = [pixel(pt) for pt in row.grid_box]
        draw.line([*boundary, boundary[0]], fill=OLD_ROI, width=4)
    if row.historical_endpoint:
        draw.line([pixel(pt) for pt in row.historical_endpoint], fill=HOLE, width=6)
    if row.historical_holes:
        holes = [pixel(pt) for pt in row.historical_holes.values()]
        draw.line([*holes, holes[0]], fill=HOLE, width=5)
        for name, point in row.historical_holes.items():
            x, y = pixel(point)
            draw.rectangle((x-9, y-9, x+9, y+9), outline=HOLE, width=5)
            label(draw, (x, y), name, HOLE, -29 if name in ("p1", "p2") else 31)
    draw_slots(panel, pixel, row.historical_slots, set(), HOLE)


def draw_physical(panel, row, pixel, reference_color):
    slots = row.final_slots
    anchors = {
        "CAM0": ("t1", "b1", "t2", "b2"),
        "CAM1": ("t10", "b10"),
        "CAM2": ("t1", "b1"),
    }[row.name]
    highlight = Image.new("RGBA", panel.size)
    shade = ImageDraw.Draw(highlight)
    reference_rgb = ImageColor.getrgb(reference_color)
    yellow = reference_color == REFERENCE_COLORS["yellow"]
    fill_rgb = (255, 225, 40) if yellow else reference_rgb
    area_alpha, line_alpha = (62, 82) if yellow else (78, 110)
    points = [pixel(slots[name]["prior"]) for name in anchors]
    if row.name == "CAM0":
        xs, ys = zip(*points)
        shade.rounded_rectangle((min(xs)-24, min(ys)-24, max(xs)+24, max(ys)+24),
                                radius=20, fill=(*fill_rgb, area_alpha), outline=(*reference_rgb, 222), width=4)
    else:
        line = [pixel(pt) for pt in row.final_rail] if row.final_rail else points
        shade.line(line, fill=(*fill_rgb, line_alpha), width=41)
        shade.line(line, fill=(*reference_rgb, 245), width=5)
    panel.paste(Image.alpha_composite(panel.convert("RGBA"), highlight).convert("RGB"))
    if row.final_rail:
        draw = ImageDraw.Draw(panel)
        for col in range(2, 12):
            top, bottom = slots.get(f"t{col}"), slots.get(f"b{col}")
            if top and bottom and bottom.get("visibility") != "OUT_OF_FOV":
                draw.line([pixel(top["prior"]), pixel(bottom["prior"])], fill=LINE, width=3)
    draw_slots(panel, pixel, slots, set(anchors), reference_color)


def create_panels(row, reference_color):
    x0, y0, x1, y1 = row.view
    height = round(PANEL_WIDTH * (y1-y0) / (x1-x0))
    image = row.raw.crop(row.view).resize((PANEL_WIDTH, height), Image.Resampling.LANCZOS)
    pixel = original_to_panel(row.view, height)
    a, b, c = (image.copy() for _ in range(3))
    draw_grid(a, pixel, row.grid_box, row.grid_start)
    draw_archived(b, row, pixel)
    draw_physical(c, row, pixel, reference_color)
    return a, b, c


def create_figure(output, reference_color):
    rows = read_rows()
    panels = [create_panels(row, reference_color) for row in rows]
    margin, row_header, gap, heading = 28, 204, 25, 103
    width = 2*margin + row_header + 3*PANEL_WIDTH + 2*gap
    height = margin + heading + sum(row[0].height for row in panels) + 2*gap
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    titles = ("A. Equal grid", "B. Landmark-based slots", "C. Physical slots")
    xs = [margin + row_header + i*(PANEL_WIDTH+gap) for i in range(3)]
    for x, title in zip(xs, titles):
        draw.text((x, 19), title, fill=INK, font=font(59, True))

    y = heading
    for row, images in zip(rows, panels):
        draw.text((margin, y+images[0].height/2), row.name, fill=INK, font=font(55, True), anchor="lm")
        for x, image in zip(xs, images):
            canvas.paste(image, (x, y))
        y += images[0].height + gap
    canvas.save(output, dpi=(600, 600), optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference-color", choices=REFERENCE_COLORS, default="yellow")
    args = parser.parse_args()
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    create_figure(path, REFERENCE_COLORS[args.reference_color])


if __name__ == "__main__":
    main()

