"""Verify the September harvest decisions and write two editable comparison tables.

Run with the bundled Codex Python (python-docx). Use --output for a fresh output folder.
"""
from __future__ import annotations

from pathlib import Path

STUDY = Path(r"D:\Googledrive\양상추 분류모델")
PAPER = STUDY / "관련논문" / "8안(Machine vision and application용 수정)"
RESULTS = PAPER / "추가 실험" / "2. 특징군과 회귀 표"
MANUSCRIPT = PAPER / "Lettuce-harvest-decision-paper_v8_Yeonjincho.docx"
SEPTEMBER = (
    STUDY.parent / "newfolder" / "양상추사진" / "양상추_테라웨이브" / "전처리,모델 성능개선"
    / "260915_0925_5. 분류와 회귀, 수확판단" / "4. 수확 판단 Late fusion"
)
OUTPUT = RESULTS / "3.5 정리"
FILENAMES = ("수확판정_고정기준_비교.docx", "Table 7.docx")
ID = "manifest_row_id"
SEPTEMBER_WEIGHT = "pred_weight_catboost_fusion_main"
P4_THRESHOLD = 0.30
WEIGHT_THRESHOLD = 120
# The archived pred_stage_only column uses a different cutoff from Table 7.
ARCHIVED_RULES = ("pred_stage_tuned", "pred_weight_120", "pred_hard_AND_120", "pred_fusion_selected")

import argparse
import csv
import hashlib
import io
import json
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from math import isclose

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor


@dataclass(frozen=True)
class Observation:
    row_id: int
    split: str
    bed: str
    slot: str
    p4: float
    stage_pred: int
    outcome: bool
    actual_weight: float
    old_weight: float
    new_weight: float


@dataclass(frozen=True)
class Score:
    tp: int
    fp: int
    fn: int
    tn: int

    @classmethod
    def from_predictions(cls, truth, estimates):
        counts = {(True, True): 0, (False, True): 0, (True, False): 0, (False, False): 0}
        for pair in zip(truth, estimates, strict=True):
            counts[pair] += 1
        return cls(counts[True, True], counts[False, True], counts[True, False], counts[False, False])

    @property
    def n_positive(self):
        return self.tp + self.fn

    @property
    def f1(self):
        return 2 * self.tp / (2 * self.tp + self.fp + self.fn)

    @property
    def balanced_accuracy(self):
        return (self.tp / self.n_positive + self.tn / (self.tn + self.fp)) / 2

    def table_row(self):
        accuracy = (self.tp + self.tn) / (self.n_positive + self.fp + self.tn)
        precision = self.tp / (self.tp + self.fp)
        recall = self.tp / self.n_positive
        return tuple(f"{value:.3f}" for value in (accuracy, precision, recall, self.f1))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    by_id = {int(row[ID]): row for row in rows}
    require(len(by_id) == len(rows), f"Duplicate row ID in {path}")
    return by_id


def check_hash(path, expected):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Hash mismatch: {path}")


def decisions(row, weight):
    p4_pass = row.p4 >= P4_THRESHOLD
    weight_pass = weight >= WEIGHT_THRESHOLD
    return p4_pass, weight_pass, row.stage_pred == 4 and weight_pass, p4_pass and weight_pass


def load_observations():
    input_dir = SEPTEMBER / "1. 데이터 분할 및 입력"
    evaluated_dir = SEPTEMBER / "2. 결합 및 평가"
    contract_path = input_dir / "input_contract.json"
    contract = read_json(contract_path)
    selection = read_json(evaluated_dir / "selection_before_test.json")
    chosen = selection["selected"][selection["primary_rule"]]
    require(selection["selection_split"] == "valid" and not selection["test_read_for_selection"],
            "Missing pre-test validation selection")
    require((chosen["p4_threshold"], chosen["weight_threshold_g"]) == (P4_THRESHOLD, WEIGHT_THRESHOLD),
            "September thresholds changed")
    require(selection["weight_model"] == contract["selected_C"] == "454columns_blend50",
            "Unexpected September weight model")
    check_hash(contract_path, selection["input_contract_sha256"])
    d_path = input_dir / "D_step_input_1288.csv"
    check_hash(d_path, contract["file_hashes"][d_path.name])
    e5_dir = RESULTS / "E5"
    e5_run = read_json(e5_dir / "E5_실행기록.json")
    require(e5_run["complete"], "E5 training is incomplete")
    e5_spec = e5_run["outputs"]["predictions"]
    e5_path = e5_dir / e5_spec["path"]
    check_hash(e5_path, e5_spec["sha256"])
    d_data, d_pred, e_data = (
        read_csv(path) for path in (d_path, evaluated_dir / "D_step_predictions_1288.csv", e5_path)
    )
    require(len(d_data) == 1288 and d_data.keys() == d_pred.keys() == e_data.keys(), "Input row IDs differ")

    rows = []
    for row_id, d in d_data.items():
        saved, e = d_pred[row_id], e_data[row_id]
        require(all(saved[name] == value for name, value in d.items() if name != SEPTEMBER_WEIGHT),
                f"September prediction row differs: {row_id}")
        require((d["split"], d["bed_name"]) == (e["split"], e["bed_name"]), f"Split or bed differs: {row_id}")
        date = datetime.strptime(d["survey_date"], "%y%m%d").date().isoformat()
        require(date == e["survey_date"], f"Survey date differs: {row_id}")
        require(float(d["fresh_weight_g"]) == float(e["fresh_weight_g"]), f"Measured weight differs: {row_id}")
        probabilities = [float(d[f"cnn_p{i}"]) for i in range(5)]
        stage = max(range(5), key=probabilities.__getitem__)
        require(stage == int(d["cnn_pred_stage"]), f"Stage probability and argmax differ: {row_id}")
        actual_weight = float(d["fresh_weight_g"])
        label = int(d["actual_stage"]) == 4 and actual_weight >= WEIGHT_THRESHOLD
        require(label == bool(int(d["harvest_ornot"])), f"Reference label differs: {row_id}")
        old_weight, new_weight = float(d[SEPTEMBER_WEIGHT]), float(e["pred_blend"])
        require(isclose(old_weight, float(saved[SEPTEMBER_WEIGHT]), rel_tol=0, abs_tol=1e-10),
                f"Archived evaluation weight differs: {row_id}")
        require(isclose(old_weight, float(e["pred_before_blend"]), rel_tol=0, abs_tol=1e-10),
                f"September Blend differs: {row_id}")
        blend = (float(e["pred_stacking"]) + float(e["pred_residual"])) / 2
        require(isclose(new_weight, blend, rel_tol=0, abs_tol=1e-10), f"E5 Blend differs: {row_id}")
        row = Observation(row_id, d["split"], d["bed_name"], d["slot_name"], probabilities[4], stage,
                          label, actual_weight, old_weight, new_weight)
        require(decisions(row, old_weight) == tuple(bool(int(saved[key])) for key in ARCHIVED_RULES),
                f"Original decision differs: {row_id}")
        rows.append(row)
    for split, stats in contract["split_summary"].items():
        group = [row for row in rows if row.split == split]
        require((len(group), sum(row.outcome for row in group), len({row.bed for row in group}))
                == (stats["rows"], stats["positive"], stats["beds"]), f"Unexpected {split} cohort")
    require(len({row.bed for row in rows}) == sum(stats["beds"] for stats in contract["split_summary"].values()),
            "A bed appears across splits")
    return rows, chosen["f1"]


def evaluate(rows, weight_field):
    truth = [row.outcome for row in rows]
    predictions = [decisions(row, getattr(row, weight_field)) for row in rows]
    return tuple(Score.from_predictions(truth, rule) for rule in zip(*predictions, strict=True))


def set_font(style, font, size):
    style.font.name = font
    style.font.size = Pt(size)
    style.font.color.rgb = RGBColor(0, 0, 0)
    style.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), font)


def add_table_border(element, edge):
    border = OxmlElement(f"w:{edge}")
    border.set(qn("w:val"), "single")
    border.set(qn("w:sz"), "6")
    border.set(qn("w:color"), "000000")
    element.append(border)


def make_fixed_rule_comparison(old_valid, new_valid, old_test, new_test, changes):
    doc = Document()
    doc.core_properties.title = "고정 수확 기준에서의 Blend 비교"
    page = doc.sections[0]
    page.page_width, page.page_height = Mm(210), Mm(297)
    page.left_margin = page.right_margin = Mm(21)
    page.top_margin = page.bottom_margin = Mm(25)
    normal, title = doc.styles["Normal"], doc.styles["Title"]
    set_font(normal, "Malgun Gothic", 10)
    set_font(title, "Malgun Gothic", 18)
    title.font.bold = True
    for border in title.element.xpath(".//w:pBdr"):
        border.getparent().remove(border)
    normal.paragraph_format.space_after = Pt(7)
    normal.paragraph_format.line_spacing = 1.14
    doc.add_paragraph(doc.core_properties.title, style="Title")
    doc.add_paragraph(
        "9월 5-fold 앙상블의 p₄와 고정 기준(p₄ ≥ 0.30, 예측 생체중 ≥ 120 g)을 적용해 "
        "9월 Blend와 새 E5 Blend를 비교했다."
    )

    rows = [
        ("고정 수확 기준", "검증 F1\n(219행)", "테스트 F1\n(268행)", "테스트 적격 검출", "오탐"),
        ("기존 p₄ + 9월 Blend", f"{old_valid.f1:.3f}", f"{old_test.f1:.3f}",
         f"{old_test.tp}/{old_test.n_positive}", str(old_test.fp)),
        ("기존 p₄ + 새 E5 Blend", f"{new_valid.f1:.3f}", f"{new_test.f1:.3f}",
         f"{new_test.tp}/{new_test.n_positive}", str(new_test.fp)),
    ]
    widths = (49, 28, 29, 39, 23)
    table = doc.add_table(rows=len(rows), cols=len(widths))
    table.autofit = False
    borders = OxmlElement("w:tblBorders")
    add_table_border(borders, "top")
    add_table_border(borders, "bottom")
    table._tbl.tblPr.append(borders)
    for col, width in zip(table.columns, widths, strict=True):
        col.width = Mm(width)
    for index, (row, values) in enumerate(zip(table.rows, rows, strict=True)):
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for col, (cell, width, value) in enumerate(zip(row.cells, widths, values, strict=True)):
            cell.width = Mm(width)
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(4)
            paragraph.paragraph_format.space_before = Pt(4)
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if col == 0 else WD_ALIGN_PARAGRAPH.CENTER
            paragraph.add_run(value).bold = index == 0
            if index == 0:
                cell_borders = OxmlElement("w:tcBorders")
                add_table_border(cell_borders, "bottom")
                cell._tc.get_or_add_tcPr().append(cell_borders)

    note = doc.add_paragraph(
        "적격 검출의 분모는 수기로 Stage 4를 부여하고 실측 생체중이 120 g 이상인 테스트 51행이다."
    )
    note.paragraph_format.space_before = Pt(7)
    if len(changes) == 1:
        row, = changes
        direction = "정탐에서 미탐" if row.outcome and row.new_weight < WEIGHT_THRESHOLD else "반대 판정"
        doc.add_paragraph(
            f"결합 규칙의 테스트 판정은 {row.bed} {row.slot}(행 ID {row.row_id}) 한 건에서 바뀌었다. "
            f"실측은 {row.actual_weight:g} g, p₄는 {row.p4:.3f}이었다. "
            f"예측 생체중은 {row.old_weight:.2f} g에서 {row.new_weight:.2f} g으로 바뀌어 "
            f"{direction}으로 전환됐다."
        )
    return doc, rows


def make_table7(reference, old_scores, new_scores):
    main = Document(reference)
    source, = [table for table in main.tables if table.cell(0, 0).text.strip() == "Harvest decision rule"]
    require(len(source.rows) == 5 and len(source.columns) == 5, "Table 7 shape changed")
    old_cells = [tuple(cell.text.strip() for cell in row.cells[1:]) for row in source.rows[1:]]
    require(old_cells == [score.table_row() for score in old_scores], "The four original Table 7 rows did not reproduce")
    require(new_scores[-1].f1 == max(score.f1 for score in new_scores), "Recheck the bold row in the manuscript table")

    doc = Document()
    doc.core_properties.title = "Table 7 Harvest decision rules"
    props = ("page_width", "page_height", "left_margin", "right_margin", "top_margin", "bottom_margin")
    for prop in props:
        setattr(doc.sections[0], prop, getattr(main.sections[0], prop))
    font = main.styles["Normal"].font
    normal = doc.styles["Normal"]
    set_font(normal, font.name, font.size.pt)
    normal.paragraph_format.space_after = Pt(6)
    caption = doc.add_paragraph()
    caption.paragraph_format.keep_with_next = True
    caption.add_run("Table 7. ").bold = True
    caption.add_run("Performance of stage-based, fresh-weight-based and combined harvest decision rules "
                    "on the test set (n = 268).")

    doc.element.body.insert(1, deepcopy(source._tbl))
    table, = doc.tables
    extra_paragraph = table.cell(0, 0).paragraphs[1]._p
    extra_paragraph.getparent().remove(extra_paragraph)
    label = table.cell(2, 0).paragraphs[0]
    cutoff, = [run for run in label.runs if run.text == "( ≥"]
    cutoff.text = "(≥"
    for row, score in zip(table.rows[1:], new_scores, strict=True):
        for cell, value in zip(row.cells[1:], score.table_row(), strict=True):
            run, = [run for paragraph in cell.paragraphs for run in paragraph.runs if run.text]
            run.text = value

    note = doc.add_paragraph(
        "Notes. p₄ denotes the Stage 4 probability from the five-fold CNN ensemble. "
        "Predicted stage refers to the class with the highest predicted probability. The final 50:50 Blend "
        "was evaluated at the thresholds selected on the Cycle 1 validation set. "
        "Reference harvest eligibility was defined as manually assigned Stage 4 and measured fresh weight "
        "≥ 120 g. Precision, recall and F1 refer to the harvest-eligible class. Bold indicates the highest F1."
    )
    note.paragraph_format.space_before = Pt(6)
    note.runs[0].font.size = Pt(10)
    return doc, [tuple(cell.text.strip() for cell in row.cells) for row in table.rows]


def verified_bytes(document, rows):
    buffer = io.BytesIO()
    document.save(buffer)
    data = buffer.getvalue()
    table, = Document(io.BytesIO(data)).tables
    require([tuple(cell.text.strip() for cell in row.cells) for row in table.rows] == rows,
            "Saved editable table did not match computed values")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output
    observations, selected_f1 = load_observations()
    valid = [row for row in observations if row.split == "valid"]
    test = [row for row in observations if row.split == "test"]
    old_valid, new_valid = (evaluate(valid, field)[-1] for field in ("old_weight", "new_weight"))
    old_test, new_test = (evaluate(test, field) for field in ("old_weight", "new_weight"))
    require(isclose(old_valid.f1, selected_f1, abs_tol=1e-12), "Archived validation F1 did not reproduce")
    changed_test = [row for row in test if decisions(row, row.old_weight)[-1] != decisions(row, row.new_weight)[-1]]
    builds = (
        make_fixed_rule_comparison(old_valid, new_valid, old_test[-1], new_test[-1], changed_test),
        make_table7(MANUSCRIPT, old_test, new_test),
    )
    payloads = [verified_bytes(*build) for build in builds]
    output.mkdir(parents=True, exist_ok=True)
    paths = [output / name for name in FILENAMES]
    require(not any(path.exists() for path in paths), f"Use a fresh output folder: {output}")
    for path, data in zip(paths, payloads, strict=True):
        with path.open("xb") as file:
            file.write(data)

    print(f"Fixed-rule F1 validation: {old_valid.f1:.6f} -> {new_valid.f1:.6f}")
    print(f"Fixed-rule F1 test: {old_test[-1].f1:.6f} -> {new_test[-1].f1:.6f}")
    print(f"New test balanced accuracy: {new_test[-1].balanced_accuracy:.6f}")
    print(f"Changed test rows: {[row.row_id for row in changed_test]}")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
