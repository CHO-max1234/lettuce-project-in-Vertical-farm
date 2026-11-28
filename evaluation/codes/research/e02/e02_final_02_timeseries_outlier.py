#!/usr/bin/env python3
"""
E02 Final Longitudinal Time-Series Stability Evaluation Script (A, B, C)
- Metric: Consecutive-day area_cm2 >= 1.5x anomaly rate
  (area_cm2(t+1) / area_cm2(t) >= 1.5 or <= 1/1.5)
- Scope: ALL rows with valid positive area_cm2 (no auto_qc_pass / bed_keep filtering)
- Aggregates multiple captures on the same (bed, camera, slot, date) by daily median.
- Reports BOTH:
  1) Calendar-adjacent pairs (delta_days == 1)  [Primary MVA Table 3 metric]
  2) Consecutive observed-date pairs (delta_days >= 1) [Sensitivity check]

Default Paths (User-specified Google Drive files):
  - A: 251226_lettuce_segmentation_area(1)_index.xlsx
  - B: bemerge_metrics.xlsx
  - C: crop_features_ver2_260911.xlsx (or full crop_features.xlsx)

Usage:
  python e02_final_02_timeseries_outlier.py
"""

import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd


DEFAULT_A = Path(
    r"G:\내 드라이브\newfolder\양상추사진\양상추_테라웨이브\RGB_윗면\4. 결과 출력 시각화\1작기(251128-251226)\2파트(251213-251226)\251226_lettuce_segmentation_area(1)_index.xlsx"
)
DEFAULT_B = Path(
    r"G:\내 드라이브\newfolder\양상추사진\양상추_테라웨이브\RGB_정면\4. 결과 출력 시각화\2작기 시각화\0413~0504\bemerge_metrics.xlsx"
)
DEFAULT_C = Path(
    r"G:\내 드라이브\newfolder\양상추사진\양상추_테라웨이브\3,4작기 실증_핵심저장\2작기\전처리\8. feature\crop_features_ver2_260911.xlsx"
)


def compute_anomalies(df: pd.DataFrame, group_cols, method: str, camera_label: str, unit: str = "area_cm2"):
    daily = df.groupby(group_cols + ["date"], as_index=False)["area"].median()
    daily = daily.sort_values(group_cols + ["date"])
    daily["prev_date"] = daily.groupby(group_cols)["date"].shift(1)
    daily["prev_area"] = daily.groupby(group_cols)["area"].shift(1)
    daily["delta_days"] = (daily["date"] - daily["prev_date"]).dt.days
    daily["ratio"] = daily["area"] / daily["prev_area"]

    results = []
    for mode, mask in [
        ("adjacent_1day", daily["delta_days"] == 1),
        ("consecutive_obs", daily["prev_area"].notna()),
    ]:
        sub = daily[mask]
        n = len(sub)
        if n == 0:
            continue
        up = int((sub["ratio"] >= 1.5).sum())
        dn = int((sub["ratio"] <= (1.0 / 1.5)).sum())
        out = up + dn
        drop20 = int((sub["ratio"] < 0.8).sum())
        tracks = int(sub.groupby(group_cols).ngroups)
        results.append(
            {
                "method": method,
                "camera": camera_label,
                "unit": unit,
                "pair_mode": mode,
                "raw_valid_rows": int(len(df)),
                "tracks": tracks,
                "pairs": n,
                "spike_ge_1.5x": up,
                "drop_le_0.67x": dn,
                "outlier_1.5x_total": out,
                "outlier_1.5x_rate_pct": round(out / n * 100.0, 2),
                "drop_gt_20pct": drop20,
                "drop_gt_20pct_rate_pct": round(drop20 / n * 100.0, 2),
            }
        )
    return results


def eval_A(path: Path):
    df = pd.read_excel(path)
    def parse_row(r):
        fn = str(r.get("filename", ""))
        pn = str(r.get("parent_name", ""))
        bd = str(r.get("bed_date", ""))
        m_bed = re.search(r"(bed\d+)", pn + " " + fn, re.I)
        m_dt = re.search(r"(\d{8})", bd + " " + pn + " " + fn)
        m_cam = re.search(r"(cam\d+)", pn + " " + fn, re.I)
        m_let = re.search(r"(lettuce[_\-]?\d+)", fn, re.I)
        return pd.Series([
            m_bed.group(1).lower() if m_bed else "unknown",
            pd.to_datetime(m_dt.group(1), format="%Y%m%d", errors="coerce") if m_dt else pd.NaT,
            m_cam.group(1).lower() if m_cam else "cam0",
            m_let.group(1).lower() if m_let else fn,
        ])

    df[["bed", "date", "cam", "let_id"]] = df.apply(parse_row, axis=1)
    df["area"] = pd.to_numeric(df["area_cm2"], errors="coerce")
    df = df.dropna(subset=["date", "area"])
    df = df[df["area"] > 0]

    rows = compute_anomalies(df, ["bed", "cam", "let_id"], "A", "ALL(cam0+cam1)")
    for c in sorted(df["cam"].unique()):
        rows.extend(compute_anomalies(df[df["cam"] == c], ["bed", "cam", "let_id"], "A", c))
    return rows


def eval_B(path: Path):
    xl = pd.ExcelFile(path)
    df = pd.read_excel(path, sheet_name=xl.sheet_names[0])
    df["date"] = pd.to_datetime(
        df["date"].astype(str).str.extract(r"(\d{8})")[0], format="%Y%m%d", errors="coerce"
    )
    df["cam"] = (
        df["crop_filename"].astype(str).str.extract(r"(cam\d+)", flags=re.I)[0].str.lower().fillna("cam2")
    )
    df["area"] = pd.to_numeric(df["area_cm2"], errors="coerce")
    df = df.dropna(subset=["date", "area"])
    df = df[df["area"] > 0]
    return compute_anomalies(df, ["bed_name", "cam", "slot_name"], "B", "cam2")


def eval_C(path: Path):
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, usecols=["camera", "bed_id", "capture_date", "physical_slot", "area_cm2"], low_memory=False)
    else:
        xl = pd.ExcelFile(path)
        sheet = "전체" if "전체" in xl.sheet_names else xl.sheet_names[0]
        df = pd.read_excel(path, sheet_name=sheet, usecols=["camera", "bed_id", "capture_date", "physical_slot", "area_cm2"])

    df["date"] = pd.to_datetime(
        df["capture_date"].astype(str).str.extract(r"(\d{8})")[0], format="%Y%m%d", errors="coerce"
    )
    df["cam"] = df["camera"].astype(str).str.lower().str.strip()
    df["bed"] = df["bed_id"].astype(str).str.lower().str.strip()
    df["slot"] = df["physical_slot"].astype(str).str.lower().str.strip()
    df["area"] = pd.to_numeric(df["area_cm2"], errors="coerce")
    df = df.dropna(subset=["date", "area"])
    df = df[df["area"] > 0]

    rows = compute_anomalies(df, ["bed", "cam", "slot"], "C", "ALL(cam0+1+2)")
    for c in sorted(df["cam"].unique()):
        rows.extend(compute_anomalies(df[df["cam"] == c], ["bed", "cam", "slot"], "C", c))
    return rows


def main():
    ap = argparse.ArgumentParser(description="E02 Final Longitudinal area_cm2 >=1.5x Anomaly Evaluation")
    ap.add_argument("--a-file", type=Path, default=DEFAULT_A)
    ap.add_argument("--b-file", type=Path, default=DEFAULT_B)
    ap.add_argument("--c-file", type=Path, default=DEFAULT_C)
    ap.add_argument("--out-dir", type=Path, default=Path("./out_e02_final"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    if args.a_file.exists():
        all_rows.extend(eval_A(args.a_file))
    else:
        print(f"[WARN] A file not found: {args.a_file}")
    if args.b_file.exists():
        all_rows.extend(eval_B(args.b_file))
    else:
        print(f"[WARN] B file not found: {args.b_file}")
    if args.c_file.exists():
        all_rows.extend(eval_C(args.c_file))
    else:
        print(f"[WARN] C file not found: {args.c_file}")

    df_res = pd.DataFrame(all_rows)
    out_csv = args.out_dir / "e02_final_timeseries_outlier_summary.csv"
    df_res.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("=== E02 Time-Series >=1.5x Outlier Summary ===")
    print(df_res.to_string(index=False))
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
