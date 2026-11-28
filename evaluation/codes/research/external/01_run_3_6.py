"""Apply the six E5 Blend checkpoints to the original Cycle 2 and 3 evaluation sets.

Run with image_env_new. Use --output to choose a new folder for the two result files.
"""
from __future__ import annotations

from pathlib import Path

STUDY = Path(r"D:\Googledrive\양상추 분류모델")
RESULTS = (
    STUDY / "관련논문" / "8안(Machine vision and application용 수정)" / "추가 실험"
    / "2. 특징군과 회귀 표"
)
E5 = RESULTS / "E5"
E5_CODE = Path(__file__).resolve().parents[1] / "E5" / "01_run_E5.py"
SOURCE = STUDY.parent / "newfolder" / "양상추사진" / "양상추_테라웨이브"
SEPTEMBER = (
    SOURCE / "전처리,모델 성능개선" / "260915_0925_5. 분류와 회귀, 수확판단" / "4. 수확 판단 Late fusion"
)
FIELD = SOURCE / "3,4작기 실증_핵심저장"
C2 = (
    Path(r"E:\newfolder_양상추") / "3작기 실증 적용" / "6. A-STEP, C-STEP" / "2. C-step"
    / "run_20261003_151953_261992"
)
C2_DECISIONS = (
    FIELD / "3작기" / "7. 수확 판단과 결과" / "261003_D-step_실증결과_검토용" / "04_개체별판정_32개체.csv"
)
C3_BASE = FIELD / "4작기 실증" / "8. A-Step, C-Step"
C3 = C3_BASE / "04_C-step" / "run_20261015_231119_378310"
C3_ENV = C3_BASE / "00_환경확인과_가공" / "run_20261015_214249_625741"
OUTPUT = RESULTS / "3.6 정리"
FILES = ("3.6_행별예측.csv", "3.6_실행기록.json")

import argparse
import runpy
from datetime import datetime, timedelta, timezone
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

BASE = "pred_weight_cnn"
WEIGHT = "fresh_weight_g"
P4_THRESHOLD = 0.30
WEIGHT_THRESHOLD = 120
TAGS = ("stacking", "residual")
CYCLES = ("Cycle 1", "Cycle 2", "Cycle 3")
COVERAGE = dict(zip(CYCLES, ((268, 268), (31, 32), (85, 89))))
KST = timezone(timedelta(hours=9))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def weight_matches(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


def read_index(path, index="record_id"):
    return pd.read_csv(path, low_memory=False, float_precision="round_trip").set_index(
        index, verify_integrity=True,
    )


def load_checkpoints(helper, design, e5_run, sources):
    records = []
    folder = E5 / "재현자료" / "models"
    sha = helper["sha256"]
    require(e5_run["catboost"] == catboost.__version__, "Use the E5 CatBoost version")
    require(tuple(e5_run["random_seeds"]) == helper["SEEDS"], "E5 seeds changed")
    for tag in TAGS:
        for seed in helper["SEEDS"]:
            model = folder / f"{tag}_{seed}.cbm"
            metadata = model.with_suffix(".json")
            record = helper["read_json"](metadata)
            expected = {
                "design_sha256": design["sha256"], "params": e5_run["params"], "seed": seed, "tag": tag,
                "columns": design["columns"][tag], "catboost": catboost.__version__,
            }
            require(record["specification"] == expected and record["model"] == model.name,
                    f"E5 model specification differs: {model.name}")
            require(sha(model) == record["model_sha256"], f"E5 model file differs: {model.name}")
            sources[f"{tag}_{seed}_checkpoint"] = model
            sources[f"{tag}_{seed}_checkpoint_receipt"] = metadata
            records.append(record)
    return records, folder


def external_sources():
    files = {}
    for prefix, root, ledger in (
        ("c2", C2, "개체별결과.csv"), ("c3", C3, "01_current89_A_C_comparison.csv"),
    ):
        files.update({
            f"{prefix}_eval": root / "실증평가" / ledger,
            f"{prefix}_features": root / "02_C_step_model_features.csv",
            f"{prefix}_predictions": root / "01_C_step_predictions.csv",
            f"{prefix}_probabilities": root / "stage_probabilities.npy",
            f"{prefix}_receipt": root / "completion.json",
        })
    return dict(files, c2_decisions=C2_DECISIONS,
                c3_hourly=C3_ENV / "02_environment_hourly_audit.csv",
                c3_daily=C3_ENV / "03_environment_daily_base_Cstep.csv")


def stage_gate(p4, weight):
    return p4.ge(P4_THRESHOLD) & weight.ge(WEIGHT_THRESHOLD)


def cycle1_inputs(sources, helper, e5_run):
    c_input = helper["read_json"](sources["harvest_contract"])
    selection = helper["read_json"](sources["harvest_selection"])
    require(helper["sha256"](sources["harvest_contract"]) == selection["input_contract_sha256"],
            "Harvest contract hash mismatch")
    chosen = selection["selected"][selection["primary_rule"]]
    require(selection["selection_split"] == "valid" and not selection["test_read_for_selection"]
            and (chosen["p4_threshold"], chosen["weight_threshold_g"]) == (P4_THRESHOLD, WEIGHT_THRESHOLD),
            "The frozen validation thresholds differ")
    require(c_input["split_summary"]["test"]["rows"] == 268 and c_input["split_summary"]["test"]["positive"] == 51,
            "Cycle 1 cohort mismatch")
    id_col = "manifest_row_id"
    stored = read_index(sources["e5_predictions"], id_col)
    original = read_index(sources["c1_harvest"], id_col)
    require(set(original.index) == set(stored.index) and len(original) == 1288, "Cycle 1 study IDs differ")
    for key in ("predictions", "design"):
        require(helper["sha256"](sources[f"e5_{key}"]) == e5_run["outputs"][key]["sha256"],
                f"E5 {key} hash mismatch")
    with np.load(sources["e5_design"], allow_pickle=False) as archive:
        keys = archive[id_col][archive["split"] == "test"]
        feature_names = archive["feature_names"].tolist()
        x = pd.DataFrame(archive["X"][archive["split"] == "test"], index=keys, columns=feature_names)
        frozen_y = archive["y"][archive["split"] == "test"]
    truth, previous = original.loc[keys], stored.loc[keys]
    require(truth.split.eq("test").all() and previous.split.eq("test").all() and truth.bed_name.nunique() == 19,
            "Cycle 1 evaluation split differs")
    np.testing.assert_array_equal(truth.bed_name, previous.bed_name)
    np.testing.assert_array_equal(truth[WEIGHT], frozen_y)
    np.testing.assert_array_equal(truth[WEIGHT], previous[WEIGHT])
    weight_matches(previous.pred_cnn, x[BASE])
    weight_matches(previous.pred_before_blend, truth.pred_weight_catboost_fusion_main)
    require(stage_gate(truth.cnn_p4, truth.pred_weight_catboost_fusion_main)
            .equals(truth.pred_fusion_selected.astype(bool)), "Cycle 1 archived decisions differ")
    cohort = pd.DataFrame({
        "sample_id": keys, "record_id": "", "survey_date": previous.survey_date, "bed": truth.bed_name,
        "slot": truth.slot_name, "actual_stage": truth.actual_stage, WEIGHT: truth[WEIGHT],
        "p4": truth.cnn_p4, "baseline_weight_g": x[BASE],
        "previous_blend_g": truth.pred_weight_catboost_fusion_main,
        "included": True, "archived_status": "OK", "archived_reason": "",
    }, index=x.index)
    np.testing.assert_array_equal(cohort.actual_stage.eq(4) & cohort[WEIGHT].ge(WEIGHT_THRESHOLD),
                                  truth.harvest_ornot.astype(bool))
    return x, cohort, previous


def cycle3_daily(sources):
    hourly = pd.read_csv(sources["c3_hourly"], parse_dates=["date"], float_precision="round_trip")
    daily = pd.read_csv(sources["c3_daily"], parse_dates=["date"], float_precision="round_trip")
    daily = daily.set_index("date", verify_integrity=True).sort_index()
    require(daily.index.equals(pd.date_range(daily.index.min(), daily.index.max())), "Cycle 3 daily dates differ")
    require(hourly.stress_hour_valid.equals(hourly.minute_count.ge(48)), "Usable hours differ")
    ok = hourly.loc[hourly.stress_hour_valid].copy()
    ok["heat_hours_28_ratio"] = ok.temp_mean.gt(28)
    ok["heat_degree_hours_28"] = (ok.temp_mean - 28).clip(lower=0)
    ok["vpd_hours_ratio_1_8"] = ok.vpd_mean.ge(1.8)
    ok["vpd_degree_hours_1_8"] = (ok.vpd_mean - 1.8).clip(lower=0)
    ok["hot_dry_load_28_1_8"] = ok.heat_degree_hours_28 * ok.vpd_degree_hours_1_8
    for name, method in (
        ("heat_hours_28_ratio", "mean"), ("heat_degree_hours_28", "sum"), ("vpd_hours_ratio_1_8", "mean"),
        ("vpd_degree_hours_1_8", "sum"), ("hot_dry_load_28_1_8", "sum"),
    ):
        values = ok.groupby("date")[name].agg(method)
        weight_matches(daily[name], values.reindex(daily.index))
        daily[name] = values
    daily["capped_gdd_day"] = (daily.temp_mean.clip(upper=23) - 5).clip(lower=0)
    daily["capped_gdd_cum"] = daily.capped_gdd_day.cumsum()
    daily["daily_average_ec"] = daily.ec_mean
    require(daily[["water_air_gap_day", "water_air_gap_day_abs"]].isna().to_numpy().all(),
            "Cycle 3 daylight-dependent measurements require a verified definition")
    return daily


def environment_inputs(x, cycle, dates, env_columns, daily):
    if cycle == 2:
        existing = x.columns.intersection(env_columns)
        require(x[existing].isna().to_numpy().all(), "Cycle 2 archived environment should be missing")
        x[list(env_columns)] = np.nan
        return
    for column in env_columns:
        if column in daily:
            x[column] = daily[column].reindex(dates - pd.Timedelta(days=1)).to_numpy()
    for destination, source in (
        ("past_7d_capped_gdd_sum", "capped_gdd_day"), ("past_7d_hot_dry_load_sum", "hot_dry_load_28_1_8"),
    ):
        rolling = {
            day: daily.loc[(daily.index >= day - pd.Timedelta(days=7)) & (daily.index < day), source].sum(min_count=1)
            for day in dates.unique()
        }
        x[destination] = dates.map(rolling)


def external_inputs(cycle, sources, names, env_columns, daily):
    prefix = f"c{cycle}"
    x_all = read_index(sources[f"{prefix}_features"])
    old = read_index(sources[f"{prefix}_predictions"])
    eval_set = read_index(sources[f"{prefix}_eval"])
    included = eval_set.c_step_status.eq("OK")
    ids = eval_set.index[included]
    require((len(ids), len(eval_set)) == COVERAGE[f"Cycle {cycle}"], "External evaluation counts changed")
    require(set(ids) == set(eval_set.index.intersection(x_all.index)), "External evaluation IDs differ")
    chosen = old.loc[eval_set.index]
    require(chosen.c_step_status.equals(eval_set.c_step_status), "A prior row exclusion changed")
    x = x_all.loc[ids].rename(columns={"mask_area_px": "roi_area_px"}).copy()
    np.testing.assert_array_equal(x.roi_area_px, chosen.loc[ids, "roi_area_px"])
    np.testing.assert_array_equal(x.embedding_row_index, chosen.loc[ids, "embedding_row_index"])
    x["days_since_stage3"] = x.days_since_stage3_first.combine_first(x.days_since_stage3)
    probabilities = np.load(sources[f"{prefix}_probabilities"], allow_pickle=False)
    indices = chosen.loc[ids, "embedding_row_index"].to_numpy(dtype=int)
    require((indices >= 0).all() and indices.max() < len(probabilities), "Invalid p4 row index")
    p4 = pd.Series(probabilities[indices, 4], index=ids)
    weight_matches(p4, x.cnn_p4)
    require(p4.between(0, 1).all(), "Invalid five-fold Stage 4 probability")
    weight_matches(x[BASE], chosen.loc[ids, "pred_weight_g"])
    weight_matches(eval_set.loc[ids, "c_step_pred_weight_g"], chosen.loc[ids, "c_step_pred_weight_g"])
    stage_column, sample_column = ("human_label", "sample_key") if cycle == 2 else ("Stage_human", "item_id")
    stage = chosen.loc[ids, "cnn_pred_stage"]
    labels = sorted(set(eval_set[stage_column].astype(int)) | set(stage.astype(int))) if cycle == 2 else [0, 1, 2]
    macro_f1 = float(f1_score(eval_set.loc[ids, stage_column], stage, labels=labels, average="macro", zero_division=0))
    if cycle == 2:
        archived = read_index(sources["c2_decisions"]).loc[eval_set.index]
        require(archived.d_step_status.eq("OK").equals(included), "Cycle 2 harvest coverage differs")
        weight_matches(p4, archived.loc[ids, "five_fold_p4"])
        np.testing.assert_array_equal(archived[sample_column], eval_set[sample_column])
        weight_matches(eval_set[WEIGHT], archived[WEIGHT])
        np.testing.assert_array_equal(eval_set[stage_column], archived[stage_column])
        np.testing.assert_array_equal(stage, archived.loc[ids, "cnn_pred_stage"])
        require(stage_gate(p4, chosen.loc[ids, "c_step_pred_weight_g"])
                .equals(archived.loc[ids, "prediction"].astype(bool)), "Cycle 2 archived decisions differ")
        dates = pd.to_datetime(chosen.loc[ids, "capture_date"].astype(str), format="%Y%m%d")
    else:
        weight_matches(p4, eval_set.loc[ids, "a_stage_p4"])
        np.testing.assert_array_equal(stage, eval_set.loc[ids, "cnn_pred_stage"])
        dates = pd.to_datetime(chosen.loc[ids, "capture_timestamp"], format="mixed")
        np.testing.assert_array_equal(dates, pd.to_datetime(chosen.loc[ids, "target_cutoff"], format="mixed"))
        if eval_set.capture_timestamp.notna().all():
            np.testing.assert_array_equal(dates, pd.to_datetime(eval_set.loc[ids, "capture_timestamp"], format="mixed"))
    environment_inputs(x, cycle, dates.dt.normalize(), env_columns, daily)
    selected = x.loc[:, names]
    require(selected.shape == (len(ids), 303) and not np.isinf(selected.to_numpy()).any(),
            "External E5 input has the wrong shape or infinite values")
    frame = pd.DataFrame({
        "sample_id": eval_set[sample_column], "record_id": eval_set.index, "survey_date": eval_set.survey_date,
        "bed": eval_set.bed_id, "slot": eval_set.physical_slot, "actual_stage": eval_set[stage_column],
        WEIGHT: eval_set[WEIGHT], "p4": p4.reindex(eval_set.index), "baseline_weight_g": x[BASE].reindex(eval_set.index),
        "previous_blend_g": eval_set.c_step_pred_weight_g, "included": included,
        "archived_status": eval_set.c_step_status, "archived_reason": eval_set.c_step_error.fillna(""),
    }, index=eval_set.index)
    require(frame.sample_id.is_unique, "Duplicate external sample IDs")
    return selected, frame, dict(macro_f1=macro_f1, labels=labels, n=len(ids))


def confusion(reference, predicted):
    tp = int((reference & predicted).sum())
    fp = int((~reference & predicted).sum())
    fn = int((reference & ~predicted).sum())
    tn = int((~reference & ~predicted).sum())
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "eligible": tp + fn,
        "f1": None if tp + fn == 0 else 2 * tp / (2 * tp + fp + fn),
        "recall": None if tp + fn == 0 else tp / (tp + fn),
    }


def summarize(frame, metrics, stage_metrics, env_count):
    used = frame.loc[frame.included]
    truth = used.reference_harvest_eligible
    values = {
        "target": len(frame), "valid": len(used),
        "reference_eligible": int(truth.sum()),
        "heading_stage": stage_metrics, "observed_environment_per_column": env_count,
        "image_based": metrics(used[WEIGHT], used.baseline_weight_g),
        "previous": {
            "regression": metrics(used[WEIGHT], used.previous_blend_g),
            "harvest": confusion(truth, used.previous_harvest.astype(bool)),
        },
        "e5": {
            "regression": metrics(used[WEIGHT], used.e5_blend_g),
            "harvest": confusion(truth, used.e5_harvest.astype(bool)),
        },
    }
    changes = used.loc[used.previous_harvest.ne(used.e5_harvest), "sample_id"]
    values["changed_harvest_sample_ids"] = changes.astype(str).tolist()
    values["excluded_sample_ids"] = frame.loc[~frame.included, "sample_id"].astype(str).tolist()
    return values


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUTPUT)
    output = cli.parse_args().output
    started = perf_counter()
    helper = runpy.run_path(str(E5_CODE))
    run = helper["read_json"](E5 / "E5_실행기록.json")
    require(run["complete"], "E5 needs a completed run")
    sources = dict(
        external_sources(), e5_code=E5_CODE, e5_receipt=E5 / "E5_실행기록.json",
        e5_predictions=E5 / run["outputs"]["predictions"]["path"], e5_design=E5 / run["outputs"]["design"]["path"],
        harvest_contract=SEPTEMBER / "1. 데이터 분할 및 입력" / "input_contract.json",
        harvest_selection=SEPTEMBER / "2. 결합 및 평가" / "selection_before_test.json",
        c1_harvest=SEPTEMBER / "2. 결합 및 평가" / "D_step_predictions_1288.csv",
    )
    x1, ledger1, e5_saved = cycle1_inputs(sources, helper, run)
    names = x1.columns.tolist()
    require(len(names) == 303 and names[-1] == BASE, "E5 input sequence differs")
    columns = dict(stacking=names, residual=names[:-1])
    records, folder = load_checkpoints(helper, dict(sha256=run["outputs"]["design"]["sha256"], columns=columns),
                                       run, sources)
    env_columns = helper["ENV_12"]
    daily = cycle3_daily(sources)
    x2, ledger2, s2 = external_inputs(2, sources, names, env_columns, daily)
    x3, ledger3, s3 = external_inputs(3, sources, names, env_columns, daily)
    sizes = tuple((len(x), len(ledger)) for x, ledger in ((x1, ledger1), (x2, ledger2), (x3, ledger3)))
    require(sizes == tuple(COVERAGE.values()), "Table 9 cohort coverage differs")

    designs = pd.concat(dict(zip(CYCLES, (x1, x2, x3))), names=["cycle", "row"])
    require(designs.index.is_unique, "A model input row occurs more than once")
    prediction_time = perf_counter()
    blend, seeds = helper["predict_models"](designs, designs[[BASE]], columns, records, folder)
    prediction_time = perf_counter() - prediction_time
    for tag in (*TAGS, "blend"):
        weight_matches(blend.loc["Cycle 1", tag], e5_saved[f"pred_{tag}"])
    for tag in TAGS:
        for seed in helper["SEEDS"]:
            weight_matches(seeds.loc["Cycle 1", f"{tag}_{seed}"], e5_saved[f"pred_seed_{tag}_{seed}"])
    values = blend.rename(columns={k: f"e5_{k}_g" for k in blend})
    values = values.join(seeds.rename(columns={k: f"e5_seed_{k}_g" for k in seeds}))
    cohorts = pd.concat(dict(zip(CYCLES, (ledger1, ledger2, ledger3))), names=["cycle", "row"])
    joined = cohorts.join(values, how="left", validate="one_to_one")
    require(joined.e5_blend_g.notna().equals(joined.included), "Predictions differ from the archived coverage")
    joined["reference_harvest_eligible"] = joined.actual_stage.eq(4) & joined[WEIGHT].ge(WEIGHT_THRESHOLD)
    for key, weight in (("previous_harvest", "previous_blend_g"), ("e5_harvest", "e5_blend_g")):
        joined[key] = stage_gate(joined.p4, joined[weight]).astype("Int8").where(joined.included)
    stage = (dict(macro_f1=0.782, labels=list(range(5)), n=668, source="Original Table 9"), s2, s3)
    summaries = {}
    for cycle, stage_metrics in zip(CYCLES, stage):
        nonmissing = designs.loc[cycle, list(env_columns)].count().astype(int).to_dict()
        summaries[cycle] = summarize(joined.loc[cycle], helper["metrics"], stage_metrics, nonmissing)
        print(f"{cycle}: {summaries[cycle]['e5']}", flush=True)
    require([s["reference_eligible"] for s in summaries.values()] == [51, 3, 0], "Harvest reference counts differ")
    for cycle, (tp, fp, fn, tn) in zip(CYCLES, ((37, 14, 14, 203), (0, 0, 3, 28), (0, 0, 0, 85))):
        old = summaries[cycle]["previous"]["harvest"]
        require((old["tp"], old["fp"], old["fn"], old["tn"]) == (tp, fp, fn, tn),
                f"{cycle} archived harvest counts failed to reproduce")
    require(summaries["Cycle 1"]["e5"]["harvest"]["tp"] == 36
            and summaries["Cycle 1"]["e5"]["harvest"]["fp"] == 14, "Cycle 1 Table 7 did not reproduce")

    output.mkdir(parents=True, exist_ok=True)
    predictions, receipt = [output / name for name in FILES]
    require(not predictions.exists() and not receipt.exists(), f"Use a fresh output folder: {output}")
    export = joined.reset_index(level="cycle").reset_index(drop=True)
    export.to_csv(predictions, encoding="utf-8-sig", index=False)
    info = {
        "complete": True, "finished_at": datetime.now(KST).isoformat(),
        "thresholds": {"p4_min": P4_THRESHOLD, "predicted_weight_min_g": WEIGHT_THRESHOLD},
        "references": "Manually assigned Stage 4 and measured fresh weight >= 120 g",
        "feature_counts": {"stacking": 303, "residual": 302},
        "seed_ids": run["random_seeds"], "model_fits_this_run": 0,
        "prediction_seconds": prediction_time, "elapsed_seconds": perf_counter() - started,
        "cycles": summaries,
        "environment_policy": {
            "Cycle 2": "All 12 fields missing under the original Cycle 2 sensor-data policy.",
            "Cycle 3": "E5 formulas applied to archived hourly and daily measurements. Both daytime water–air fields missing.",
        },
        "sources": {name: {"path": str(path), "sha256": helper["sha256"](path)} for name, path in sources.items()},
        "script_sha256": helper["sha256"](Path(__file__)),
        "predictions": {"path": predictions.name, "sha256": helper["sha256"](predictions), "rows": len(export)},
    }
    helper["write_json"](receipt, info)


if __name__ == "__main__":
    main()
