"""Recalculate the E04 retrospective CAM1 comparison and its archived pair trace."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import load_workbook


EARLY = "2026-03-08 to 2026-04-12"
LATE = "2026-04-13 to 2026-05-04"
WORKBOOKS = (
    (EARLY, "260422_ocr_cam1_.xlsx", "260422_ocr_cam1", "human"),
    (LATE, "260512_ocr_cam1.xlsx", "260512_ocr_cam1", "human_visible_bed_num"),
)
IDENTITY_FILES = (
    (EARLY, "초기/B. old_new_name_key_human_rebuild.csv"),
    (LATE, "후기/C. rename_history_manifest_human_rebuild.csv"),
)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def number(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return int(parsed) if parsed.is_integer() else None


def bed_number(value):
    parsed = number(value)
    return parsed if parsed is not None and 1 <= parsed <= 95 else None


def capture_key(row, date_column="date", time_column="time"):
    return str(row[date_column]), str(row[time_column]).zfill(6)


def compare_workbooks(package):
    readings = {}
    summary = []
    disagreement_status = Counter()
    totals = Counter()
    for period, filename, sheet_name, human_column in WORKBOOKS:
        workbook = load_workbook(
            package / "01_OCR_원본" / filename, read_only=True, data_only=True
        )
        counts = Counter()
        try:
            sheet_rows = iter(workbook[sheet_name].values)
            fields = next(sheet_rows)
            for row_number, values in enumerate(sheet_rows, start=2):
                row = dict(zip(fields, values))
                if not row["image_name"]:
                    continue
                capture = capture_key(row)
                if capture in readings:
                    raise ValueError(f"Duplicate CAM1 timestamp: {capture}")
                human = bed_number(row[human_column])
                ocr = number(row["detected_num"])
                readings[capture] = {
                    "book": filename,
                    "sheet": sheet_name,
                    "row": row_number,
                    "image": row["image_name"],
                    "human": human,
                    "ocr": ocr,
                    "ocr_qc": row["qc_status"],
                }
                counts["total"] += 1
                if human is None:
                    counts["invalid_human"] += 1
                    continue
                if ocr == human:
                    counts["agreement"] += 1
                else:
                    counts["disagreement"] += 1
                    disagreement_status[row["qc_status"]] += 1
                    counts["no_ocr"] += row["qc_status"] == "NO_OCR"
        finally:
            workbook.close()
        summary.append(agreement_row(period, counts))
        totals.update(counts)
    summary.append(agreement_row("combined", totals))
    return readings, summary, disagreement_status


def agreement_row(period, counts):
    eligible = counts["agreement"] + counts["disagreement"]
    return {
        "period": period, "cam1_images": counts["total"], "valid_human": eligible,
        "agreement": counts["agreement"], "disagreement": counts["disagreement"],
        "invalid_human": counts["invalid_human"], "no_ocr_with_valid_human": counts["no_ocr"],
        "agreement_percent": round(100 * counts["agreement"] / eligible, 6),
    }


def load_identities(package, readings):
    identities = {}
    selection = Counter()
    for period, relative in IDENTITY_FILES:
        for row in csv_rows(package / "02_ID_이력" / relative):
            if row["cam"] != "cam1":
                continue
            capture = capture_key(row)
            if capture in identities:
                raise ValueError(f"Duplicate identity timestamp: {capture}")
            human = bed_number(row["human_visible_bed_num"])
            ocr = number(row["ocr_detected_num"])
            if (human, ocr) != (readings[capture]["human"], readings[capture]["ocr"]):
                raise ValueError(f"OCR workbook and identity log disagree: {capture}")
            identities[capture] = (period, row)
            selection[(period, row["decision_source"])] += 1
    return identities, selection


def load_rename_results(package):
    late_log = package / "02_ID_이력/후기/rename_apply_log_human_rebuild_v4.csv"
    completed = {}
    for row in csv_rows(late_log):
        if row["cam"] == "cam1" and row["status"] == "final_renamed":
            key = row["triplet_key_old"]
            if key in completed:
                raise ValueError(f"Duplicate completed CAM1 rename: {key}")
            completed[key] = (row["current_file_name"], row["new_file_name"])
    return completed


def trace_pairs(package, readings, identities, completed, visual_cases):
    archive = package / "03_매칭_원장"
    available = defaultdict(set)
    for row in csv_rows(archive / "crop_quality_all.csv"):
        if row["crop_file_exists"].strip().lower() in {"true", "1"}:
            pair, camera = row["pair_id"], row["camera"]
            if camera in available[pair]:
                raise ValueError(f"Duplicate available crop: {pair}, {camera}")
            available[pair].add(camera)

    trace = []
    seen_pairs = set()
    disposition = Counter()
    for pair in csv_rows(archive / "paired_manifest_42491.csv"):
        pair_id = pair["pair_id"]
        if pair_id in seen_pairs:
            raise ValueError(f"Duplicate pair ID: {pair_id}")
        seen_pairs.add(pair_id)
        cameras = available.get(pair_id, set())
        if "cam2" not in cameras or not cameras.intersection({"cam0", "cam1"}):
            continue
        capture = capture_key(pair, "capture_date", "capture_time")
        if capture not in identities:
            disposition["identity_timestamp_missing"] += 1
            continue
        period, identity = identities[capture]
        raw = readings[capture]
        human = raw["human"]
        if human is None:
            disposition["valid_human_reading_missing"] += 1
            continue
        if pair["bed_id"] != f"bed{human:02d}":
            disposition["pair_id_differs_from_human_record"] += 1
            continue
        if raw["ocr"] == human:
            disposition["initial_ocr_agrees"] += 1
            continue
        disposition["initial_ocr_missing_or_differs"] += 1
        previous_name = identity["current_file_name"]
        new_name = identity["new_file_name"]
        rename_applied = period == LATE and completed.get(identity["triplet_key_old"]) == (
            previous_name, new_name
        )
        changed_bed = (
            rename_applied and previous_name.split("_", 1)[0] != new_name.split("_", 1)[0]
        )
        visual = visual_cases.get(capture, {})
        trace.append({
            "period": period, "capture_date": capture[0], "capture_time": capture[1],
            "pair_id": pair_id, "observation_key": pair["observation_key"],
            "physical_slot": pair["physical_slot"], "top_camera": pair["top_camera"],
            "ocr_workbook": raw["book"], "ocr_sheet": raw["sheet"], "ocr_excel_row": raw["row"],
            "initial_ocr": raw["ocr"], "initial_ocr_qc": raw["ocr_qc"],
            "archived_human_bed": human, "paired_bed_id": pair["bed_id"],
            "decision_source": identity["decision_source"],
            "previous_cam1_name": previous_name, "new_cam1_name": new_name,
            "late_final_rename_logged": rename_applied, "late_bed_prefix_changed": changed_bed,
            "cam1_visual_bed": visual.get("cam1_visible_bed", ""),
            "cam1_visual_decision": visual.get("review_status", "no_new_visual_review"),
            "top_source_image_name": pair["top_source_image_name"],
            "cam2_source_image_name": pair["cam2_source_image_name"],
        })

    if set(available) - seen_pairs:
        raise ValueError("An available crop references an unknown pair ID")
    front_count = sum("cam2" in cams for cams in available.values())
    return trace, front_count, disposition


def count_captures(rows):
    return len({(r["capture_date"], r["capture_time"]) for r in rows})


def trace_summary(rows):
    return {"captures": count_captures(rows), "paired_observations": len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    package = args.package
    output = args.output_dir or package / "07_검산"

    visual_cases = {}
    for row in csv_rows(package / "04_사례/CAM1_판독기록.csv"):
        if not (package / row["cam1_original"]).is_file():
            raise FileNotFoundError(row["cam1_original"])
        visual_cases[capture_key(row, "capture_date", "capture_time")] = row
    readings, agreement, disagreement_status = compare_workbooks(package)
    identities, selection = load_identities(package, readings)
    completed = load_rename_results(package)
    trace, front_count, dispositions = trace_pairs(
        package, readings, identities, completed, visual_cases
    )
    reviewed = [r for r in trace if r["cam1_visual_bed"]]
    flagged = [r for r in reviewed if int(r["cam1_visual_bed"]) != r["archived_human_bed"]]
    if count_captures(reviewed) != len(visual_cases):
        raise ValueError("A visually reviewed capture is absent from the observed pair trace")
    actual_changed = [r for r in trace if r["late_bed_prefix_changed"]]

    operations = Counter(
        f'{row["status"]}/{row["ocr_status"]}'
        for row in csv_rows(package / "02_ID_이력/운영/frame_manifest.csv")
        if row["camera"] == "cam1"
    )
    result = {
        "ocr_agreement_with_archived_human_readings": agreement,
        "disagreement_ocr_qc_status": dict(disagreement_status),
        "cam1_identity_decision_source": {
            f"{period} / {source}": count for (period, source), count in selection.items()
        },
        "cam1_operational_status_counts": dict(sorted(operations.items())),
        "front_crop_observations": front_count,
        "front_and_top_crop_observations": sum(dispositions.values()),
        "archived_pair_trace_dispositions": dict(dispositions),
        "ocr_disagreement_pair_trace": trace_summary(trace),
        "pair_trace_by_period": {
            p: trace_summary([r for r in trace if r["period"] == p]) for p in (EARLY, LATE)
        },
        "late_completed_bed_prefix_change_subset": trace_summary(actual_changed),
        "visual_review_cases": trace_summary(reviewed),
        "visual_disagreement_subset_of_pair_trace": trace_summary(flagged),
        "visual_disagreement_pair_ids": [r["pair_id"] for r in flagged],
    }

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "E04_OCR_일치율.csv", agreement)
    write_csv(output / "E04_매칭_추적.csv", trace)
    write_csv(output / "E04_사례_매칭관측.csv", reviewed)
    (output / "E04_검산_요약.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

