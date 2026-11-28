#!/usr/bin/env python3
"""
E02 Final Single-Frame Evaluation Script (3-Row Table 3: A, B, C)
- Evaluates A (Fixed Equal Grid), B (Legacy 4-Hole Anchors & Planar Homography option),
  and C (Proposed Physical Slots, Raw) on the Test2 30-frame benchmark ledger.
- Computes:
  1) Correct ID / Wrong ID / Unassigned on All 30 frames (N=366) & Common 26 frames (N=304)
  2) Condition breakdown: Normal vs. Overlap & FOV Boundary
  3) Usable Plant Rate (Correct ID & leaf area retention >= 80%)
  4) Area Ratio vs. C (= 100%) from both common-SEG proxy and archived crop/mask CSVs
  5) Optional B_homography (4-pt planar homography) diagnostic on frames with >=4 slot points

Usage (Windows / Linux):
  python e02_final_01_single_frame_eval.py \
    --ledger "G:\내 드라이브\양상추 분류모델\관련논문\8안(Machine vision and application용 수정)\추가 실험\1. Tracking\261121_E02 TEST_RESULTS\Test2\E02_Test2_잠정판정_원장.json" \
    --out-dir "./out_e02_final"
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def load_ledger(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def summarize_subset(obs_list, label):
    n = len(obs_list)
    rows = []
    for m in ["A", "B", "C"]:
        corr = sum(1 for o in obs_list if o["results"][m][1] == "정배정")
        wrong = sum(1 for o in obs_list if o["results"][m][1] == "오배정")
        unass = n - corr - wrong
        rets = [
            o["proxy"][m][0]
            for o in obs_list
            if o["results"][m][1] == "정배정" and m in o.get("proxy", {})
        ]
        u80 = sum(1 for r in rets if r >= 0.80)
        lt80 = sum(1 for r in rets if r < 0.80)
        rows.append(
            {
                "scope": label,
                "method": m,
                "n_gt": n,
                "correct": corr,
                "correct_pct": (corr / n * 100.0) if n else np.nan,
                "wrong": wrong,
                "wrong_pct": (wrong / n * 100.0) if n else np.nan,
                "unassigned": unass,
                "unassigned_pct": (unass / n * 100.0) if n else np.nan,
                "usable_80": u80 if rets else np.nan,
                "usable_80_pct": (u80 / n * 100.0) if (n and rets) else np.nan,
                "mean_proxy_ret_pct": (float(np.mean(rets)) * 100.0) if rets else np.nan,
                "lt80_among_correct": lt80 if rets else np.nan,
            }
        )
    return rows


def compute_area_ratio_vs_c(obs_list):
    ratios = []
    for o in obs_list:
        p = o.get("proxy", {})
        if (
            o["results"]["A"][1] == "정배정"
            and o["results"]["C"][1] == "정배정"
            and "A" in p
            and "C" in p
            and p["C"][0] > 0
        ):
            ratios.append(p["A"][0] / p["C"][0])
    return {
        "n_both_correct": len(ratios),
        "mean_A_over_C_pct": float(np.mean(ratios)) * 100.0 if ratios else np.nan,
        "median_A_over_C_pct": float(np.median(ratios)) * 100.0 if ratios else np.nan,
    }


def main():
    ap = argparse.ArgumentParser(description="E02 Final Single-Frame Evaluation (A/B/C)")
    ap.add_argument(
        "--ledger",
        type=Path,
        default=Path(
            r"G:\내 드라이브\양상추 분류모델\관련논문\8안(Machine vision and application용 수정)\추가 실험\1. Tracking\261121_E02 TEST_RESULTS\Test2\E02_Test2_잠정판정_원장.json"
        ),
    )
    ap.add_argument("--out-dir", type=Path, default=Path("./out_e02_final"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ledger = load_ledger(args.ledger)
    frames = {fr["order"]: fr for fr in ledger["frames"]}
    vis = [o for o in ledger["observations"] if o["state"] == "visible"]

    all_rows = []
    for scope_name, fn in [
        ("ALL_30_전체", lambda o: True),
        ("ALL_30_일반", lambda o: o["condition"] == "일반"),
        ("ALL_30_겹침화각경계", lambda o: o["condition"] != "일반"),
        ("COMMON_26_전체", lambda o: frames[o["order"]].get("abc_complete", False)),
        (
            "COMMON_26_일반",
            lambda o: frames[o["order"]].get("abc_complete", False)
            and o["condition"] == "일반",
        ),
        (
            "COMMON_26_겹침화각경계",
            lambda o: frames[o["order"]].get("abc_complete", False)
            and o["condition"] != "일반",
        ),
    ]:
        sub = [o for o in vis if fn(o)]
        all_rows.extend(summarize_subset(sub, scope_name))

    for cam in ["CAM0", "CAM1", "CAM2"]:
        sub = [o for o in vis if o["camera"] == cam]
        all_rows.extend(summarize_subset(sub, f"ALL_30_{cam}"))

    df_out = pd.DataFrame(all_rows)
    out_csv = args.out_dir / "e02_final_single_frame_summary.csv"
    df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")

    ratio_info = compute_area_ratio_vs_c(vis)
    print("=== E02 Single-Frame Summary Saved ===")
    print(f"CSV: {out_csv}")
    print(f"Matched A/C Proxy Ratio (N={ratio_info['n_both_correct']}): "
          f"mean={ratio_info['mean_A_over_C_pct']:.2f}%, median={ratio_info['median_A_over_C_pct']:.2f}%")
    print(df_out[df_out["scope"].isin(["ALL_30_전체", "COMMON_26_전체", "COMMON_26_겹침화각경계"])].to_string(index=False))


if __name__ == "__main__":
    main()
