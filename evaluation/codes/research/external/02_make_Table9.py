"""Create an editable Table 9 from the checked E5 external evaluation receipt."""
from pathlib import Path

PAPER = (
    Path(r"D:\Googledrive\양상추 분류모델") / "관련논문"
    / "8안(Machine vision and application용 수정)"
)
REFERENCE = PAPER / "Lettuce-harvest-decision-paper_v8_Yeonjincho.docx"
RESULTS = PAPER / "추가 실험" / "2. 특징군과 회귀 표" / "3.6 정리"
NAME = "Table 9.docx"

import argparse
import json
from copy import deepcopy

from docx import Document
from docx.shared import Pt


def regression_cell(scores):
    value = f"{scores['mae']:.2f} / {scores['r2']:.3f}"
    return value.replace("-", "−")


def harvest_cell(scores):
    if scores["eligible"] == 0:
        return "N/A"
    if scores["f1"] == 0:
        return "0.0 / 0.0"
    return f"{scores['f1']:.3f} / {100 * scores['recall']:.1f}"


def replace_number(cell, text):
    run, *remaining = [r for p in cell.paragraphs for r in p.runs if r.text]
    run.text = text
    for unused in remaining:
        unused._element.getparent().remove(unused._element)


def build(receipt, source):
    d = json.loads(receipt.read_text(encoding="utf-8"))
    assert d["complete"] and d["model_fits_this_run"] == 0
    assert d["thresholds"] == {"p4_min": 0.30, "predicted_weight_min_g": 120}
    assert tuple(d["cycles"]) == ("Cycle 1", "Cycle 2", "Cycle 3")
    cycles = list(d["cycles"].values())
    original = Document(source)
    original_table, = [
        t for t in original.tables if t.cell(0, 0).text.strip() == "Evaluation item"
        and len(t.rows) == 7 and len(t.columns) == 5
    ]
    original_cells = [[cell.text.strip() for cell in row.cells] for row in original_table.rows]
    for col, scores in enumerate(cycles, 2):
        assert original_cells[1][col].split()[0] == str(scores["valid"])
        assert original_cells[1][col].split()[2] == str(scores["target"])
        assert original_cells[2][col] == f"{scores['heading_stage']['macro_f1']:.3f}"
        assert original_cells[3][col] == regression_cell(scores["image_based"])
        assert original_cells[4][col] == regression_cell(scores["previous"]["regression"])
        assert original_cells[5][col] == str(scores["reference_eligible"])
        assert original_cells[6][col].removesuffix(" b") == harvest_cell(scores["previous"]["harvest"])

    doc = Document()
    doc.core_properties.title = "Table 9 Temporal external validation across cultivation cycles"
    for name in ("page_width", "page_height", "left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(doc.sections[0], name, getattr(original.sections[0], name))
    doc.styles["Normal"].font.name = original.styles["Normal"].font.name
    doc.styles["Normal"].font.size = original.styles["Normal"].font.size
    doc.styles["Normal"].paragraph_format.space_after = Pt(6)
    caption = doc.add_paragraph()
    caption.paragraph_format.keep_with_next = True
    caption.add_run("Table 9. ").bold = True
    title, = [p.text for p in original.paragraphs if p.text.startswith("Table 9. ")]
    caption.add_run(title.removeprefix("Table 9. "))
    doc.element.body.insert(1, deepcopy(original_table._tbl))
    table, = doc.tables
    for cell in (table.cell(0, 2), table.cell(4, 0)):
        for paragraph in cell.paragraphs[1:]:
            assert not paragraph.text.strip()
            paragraph._p.getparent().remove(paragraph._p)
    recall_label, = [r for r in table.cell(6, 1).paragraphs[0].runs if "Recall (%)" in r.text]
    recall_label.text = recall_label.text.replace(" / Recall (%)", " /\nRecall (%)")
    for col, scores in enumerate(cycles, 2):
        replace_number(table.cell(4, col), regression_cell(scores["e5"]["regression"]))
        if scores["reference_eligible"]:
            replace_number(table.cell(6, col), harvest_cell(scores["e5"]["harvest"]))
        else:
            assert col == 4 and original_cells[6][col] == "N/A b"

    c3 = cycles[-1]["e5"]["harvest"]
    notes = (
        ("", "Notes. The 50:50 Blend was trained on Cycle 1 and applied directly to Cycles 2 and 3. "
         "The fixed harvest rule required a five-fold ensemble Stage 4 probability of at least 0.30 "
         "and a predicted fresh weight of at least 120 g. Reference eligibility required manually "
         "assigned Stage 4 and measured fresh weight ≥ 120 g. Harvest F1 and recall refer to the "
         "eligible class. Cycle 3 macro-F1 was averaged across reference stages 0–2."),
        ("a", "For Cycle 1, heading-stage classification used 668 test images from 19 held-out beds. "
         "Fresh-weight prediction and harvest decisions used 268 test samples matched to measured fresh weight."),
        ("b", "Cycle 3 had zero reference harvest-eligible samples, so positive-class F1 and recall "
         f"are reported as N/A. It yielded {c3['tn']} true negatives and {c3['fp']} false positives."),
    )
    for mark, text in notes:
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_before = Pt(4 if not mark else 0)
        if mark:
            run = paragraph.add_run(mark)
            run.font.superscript = True
            run.font.size = Pt(10)
            paragraph.add_run(" ").font.size = Pt(10)
        paragraph.add_run(text).font.size = Pt(10)

    new_cells = [[cell.text.strip() for cell in row.cells] for row in table.rows]
    for index in (0, 1, 2, 3, 5):
        assert new_cells[index] == original_cells[index]
    return doc, new_cells, [p.text for p in doc.paragraphs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.results / NAME
    if output.exists():
        raise FileExistsError(output)
    doc, cells, paragraphs = build(args.results / "3.6_실행기록.json", REFERENCE)
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)
    checked = Document(output)
    assert [[c.text.strip() for c in row.cells] for row in checked.tables[0].rows] == cells
    assert [p.text for p in checked.paragraphs] == paragraphs
    print(output)


if __name__ == "__main__":
    main()
