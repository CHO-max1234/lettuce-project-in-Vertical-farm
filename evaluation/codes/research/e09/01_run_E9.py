"""Compare 303 and 305 inputs on the same simultaneous top/front observations.

Run in image_env_new. Use --check-inputs for an audit with no output writes.
"""
from __future__ import annotations

from pathlib import Path

STUDY = Path(r"D:\Googledrive\양상추 분류모델")
RESULTS = (
    STUDY / "관련논문" / "8안(Machine vision and application용 수정)" / "추가 실험"
    / "2. 특징군과 회귀 표" / "E9"
)
E5_RESULTS = RESULTS.parent / "E5"
E5_CODE = Path(__file__).resolve().parents[1] / "E5" / "01_run_E5.py"
SEPTEMBER = (
    STUDY.parent / "newfolder" / "양상추사진" / "양상추_테라웨이브" / "전처리,모델 성능개선"
    / "260915_0925_5. 분류와 회귀, 수확판단"
)
CAM2 = SEPTEMBER / "2. A-step embedding based regression"
TOP_MANIFEST = (
    SEPTEMBER / "3. C-step direct&residual regression" / "1. 데이터 생성 및 병합"
    / "01. 기준자료" / "current_manifest.csv"
)

import argparse
import json
import runpy
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import catboost
from catboost import CatBoostRegressor, Pool
import numpy as np
import pandas as pd

ID = "manifest_row_id"
TARGET = "fresh_weight_g"
PERIODS = ("5월 4일 이전", "5월 4일 당일")
TRAIN_SHARES = dict(zip(PERIODS, (0.4, 0.6)))
SPLITS = ("train", "valid", "test")
E5_COUNTS = dict(zip(SPLITS, (801, 219, 268)))
EXPECTED_ELIGIBLE = dict(zip(SPLITS, (554, 148, 175)))
EXPECTED_SAME_SECOND = dict(zip(SPLITS, (283, 69, 81)))
EXPECTED_PRIMARY = dict(zip(SPLITS, (234, 64, 61)))
EXPECTED_REVIEW = dict(zip(SPLITS, (49, 5, 20)))
EXPECTED_PERIODS = dict(zip(SPLITS, ((47, 187), (22, 42), (16, 45))))
ADDED = ("front_height_cm", "volume_proxy")
CONFIGS = ("top_303", "top_front_305")
LABELS = dict(zip(CONFIGS, ("Top-view inputs", "Top-view inputs + front-view features")))
KST = timezone(timedelta(hours=9))
RECEIPT = "E9_실행기록.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def count_by_split(meta, mask):
    return {split: int((meta.split.eq(split) & mask).sum()) for split in SPLITS}


def id_align(table, ids, name):
    table = table.set_index(ID, verify_integrity=True)
    require(set(table.index) == set(ids), f"Different row IDs in {name}")
    return table.loc[ids]


def parse_stamp(date, clock):
    date, clock = (pd.to_numeric(part, errors="raise") for part in (date, clock))
    require((date.mod(1).eq(0) & clock.mod(1).eq(0)).all(), "Incomplete dated timestamp")
    return pd.to_datetime(
        date.astype(int).astype(str).str.zfill(6) + clock.astype(int).astype(str).str.zfill(6),
        format="%y%m%d%H%M%S",
    )


def filename_stamp(filenames):
    return pd.to_datetime(filenames.str.extract(r"(\d{8}_\d{6})", expand=False),
                          format="%Y%m%d_%H%M%S")


def load_e5(paths, helper, receipt):
    with np.load(paths["e5_design"], allow_pickle=False) as frozen:
        ids = pd.Index(frozen[ID], name=ID)
        names = frozen["feature_names"].tolist()
        x = pd.DataFrame(frozen["X"], index=ids, columns=names)
        meta = id_align(helper["read_csv"](paths["e5_predictions"], usecols=[
            ID, TARGET, "split", "period", "survey_date", "bed_name", "stable_plant_key",
            "prediction_cutoff", "pred_cnn",
        ]), ids, "E5 predictions")
        np.testing.assert_array_equal(meta[TARGET], frozen["y"])
        np.testing.assert_array_equal(meta.split, frozen["split"])
        np.testing.assert_array_equal(meta.pred_cnn, frozen["base_prediction"])
        np.testing.assert_array_equal(x[helper["BASE"]], frozen["base_prediction"])
    require(x.shape == (1288, 303) and ids.is_unique and x.columns.is_unique, "Unexpected E5 design")
    require(set(helper["ENV_12"]).issubset(names) and all(name not in names for name in ADDED),
            "E5 feature family check failed")
    require(count_by_split(meta, True) == E5_COUNTS, "E5 split counts changed")
    require(tuple(receipt["random_seeds"]) == helper["SEEDS"], "E5 seeds changed")
    meta["survey_date"] = pd.to_datetime(meta.survey_date, format="%Y-%m-%d")
    meta["top_timestamp"] = pd.to_datetime(meta.pop("prediction_cutoff"), format="%Y-%m-%d %H:%M:%S")
    may4 = pd.Timestamp("2026-05-04")
    require(meta.survey_date.le(may4).all(), "Unexpected survey date after May 4")
    np.testing.assert_array_equal(meta.period, np.where(meta.survey_date.eq(may4), PERIODS[1], PERIODS[0]))
    require(meta.groupby("bed_name").split.nunique().eq(1).all()
            and meta.groupby("stable_plant_key").split.nunique().eq(1).all(), "Split overlap")
    return x, meta


def select_pairs(x, meta, paths, read_csv):
    pairs = id_align(read_csv(paths["cam2_audit"]), x.index, "CAM2 pair audit")
    top = id_align(read_csv(paths["top_manifest"], usecols=[
        ID, TARGET, "bed_name", "slot_name", "split", "lettuce_key_ver2", "survey_lettuce_key_ver2",
        "crop_filename", "stable_plant_key",
    ]), x.index, "top manifest")
    for column in ("split", "bed_name", "stable_plant_key", TARGET):
        np.testing.assert_array_equal(meta[column], top[column])
    for column in ("split", "bed_name", "slot_name"):
        np.testing.assert_array_equal(pairs[column], top[column])
    np.testing.assert_array_equal(pairs.image_key, top.lettuce_key_ver2)
    np.testing.assert_array_equal(pairs.survey_key, top.survey_lettuce_key_ver2)
    np.testing.assert_array_equal(meta.top_timestamp, filename_stamp(top.crop_filename))
    eligible = pairs.front_features_eligible.eq(True)
    matched_statuses = ("KEY_MATCHED", "KEY_MATCHED_REVIEW")
    require(eligible.equals(pairs.front_pair_status.isin(matched_statuses)), "CAM2 status and eligibility disagree")
    require(count_by_split(meta, eligible) == EXPECTED_ELIGIBLE, "CAM2 eligible counts changed")
    e = pairs.loc[eligible]
    front_stamp = parse_stamp(e.front_image_date, e.front_capture_time)
    top_stamp = meta.loc[eligible, "top_timestamp"]
    np.testing.assert_array_equal(e["front_image_key"], e["image_key"])
    np.testing.assert_array_equal(top_stamp.dt.normalize(), front_stamp.dt.normalize())
    np.testing.assert_array_equal(
        top_stamp.dt.strftime("%H%M%S").astype(int), pd.to_numeric(e.top_capture_time),
    )
    np.testing.assert_array_equal((front_stamp - top_stamp).dt.total_seconds(), e.front_time_gap_seconds)
    simultaneous = meta.top_timestamp.eq(front_stamp.reindex(meta.index))
    primary = simultaneous & pairs.front_pair_status.eq("KEY_MATCHED")
    review = simultaneous & pairs.front_pair_status.eq("KEY_MATCHED_REVIEW")
    for name, mask, expected in (
        ("simultaneous", simultaneous, EXPECTED_SAME_SECOND),
        ("primary", primary, EXPECTED_PRIMARY),
        ("review", review, EXPECTED_REVIEW),
    ):
        require(count_by_split(meta, mask) == expected, f"Unexpected {name} split counts")
    for split, counts in EXPECTED_PERIODS.items():
        observed = meta.loc[primary & meta.split.eq(split), "period"].value_counts()
        require(tuple(observed.get(period, 0) for period in PERIODS) == counts, f"{split} survey dates changed")
    require(meta.loc[review & meta.split.eq("test"), "period"].eq(PERIODS[1]).all(),
            "Unexpected survey date for reviewed test observations")

    a = pairs.copy()
    a.rename(columns={"volume_proxy": "archived_front_area_height_product_cm3"}, inplace=True)
    a["survey_date"] = meta.survey_date
    a["period"] = meta.period
    a["stable_plant_key"] = meta.stable_plant_key
    a["top_timestamp"] = meta.top_timestamp
    a["front_timestamp"] = front_stamp
    a["same_second"] = simultaneous
    a["in_primary"] = primary
    a["in_auxiliary_test"] = simultaneous & meta.split.eq("test")
    a["cohort_status"] = np.select(
        (primary, review, eligible), ("included_primary", "review", "time_mismatch"), default="no_front_match",
    )
    return a


def verify_front_and_add(x, meta, audit, workbook):
    pairs = audit.loc[audit.same_second]
    feature_cols = [
        ID, "cam_source", "bed_name", "slot_name", "image_date", "crop_filename", TARGET,
        "area_cm2", "crop_size_matches_file", "assigned", "load_ok", "scale_qc",
    ]
    ledger_cols = [
        "survey_row_id", "record_id", "capture_time", "crop_path", "식별검토사유",
        "front_height_cm", "volume_proxy", "feature_source_feature_status",
        "feature_source_feature_qc", "scale_ready", "scale_verified",
        "metadata_verified", "mask_hash_verified",
    ]
    with pd.ExcelFile(workbook, engine="openpyxl") as book:
        feature = book.parse("Sheet1", usecols=feature_cols).set_index(ID, verify_integrity=True).loc[pairs.index]
        ledger = book.parse("매칭원장", usecols=ledger_cols).dropna(subset=["record_id"])
    ledger = ledger.set_index("survey_row_id", verify_integrity=True).loc[pairs.index]
    for column in ("bed_name", "slot_name"):
        np.testing.assert_array_equal(feature[column], pairs[column])
    np.testing.assert_array_equal(feature[TARGET], meta.loc[pairs.index, TARGET])
    np.testing.assert_array_equal(feature.image_date, pairs.front_image_date)
    np.testing.assert_array_equal(filename_stamp(feature.crop_filename), pairs.front_timestamp)
    np.testing.assert_array_equal(filename_stamp(ledger.crop_path), pairs.front_timestamp)
    np.testing.assert_array_equal(
        parse_stamp(pairs.front_image_date, ledger.capture_time), pairs.front_timestamp,
    )
    np.testing.assert_array_equal(ledger.record_id, pairs.front_record_id)
    require(feature.cam_source.eq("cam2").all() and
            feature[["crop_size_matches_file", "assigned", "load_ok"]].eq(True).to_numpy().all(),
            "Unexpected source camera or failed crop checks")
    require(ledger.feature_source_feature_status.eq("OK").all()
            and ledger.feature_source_feature_qc.eq("QC_PASS").all(), "Unexpected front feature QC")
    require(ledger[["metadata_verified", "scale_ready", "mask_hash_verified"]].eq(1).to_numpy().all(),
            "Missing CAM2 ledger verification flags")
    require(ledger.scale_verified.eq(0).all(), "Unexpected physical scale verification flags")
    np.testing.assert_allclose(ledger.front_height_cm, pairs.front_height_cm, rtol=1e-12, atol=0)
    np.testing.assert_allclose(ledger.volume_proxy, pairs.archived_front_area_height_product_cm3, rtol=1e-12, atol=0)
    np.testing.assert_allclose(feature.area_cm2 * ledger.front_height_cm, ledger.volume_proxy, rtol=1e-12, atol=0)

    audit["front_review_source"] = ledger["식별검토사유"]
    audit["front_scale_qc"] = feature.scale_qc
    audit["front_scale_verified"] = ledger.scale_verified.astype("Int64")
    audit["top_area_cm2"] = x.area_cm2
    audit["volume_proxy"] = audit.top_area_cm2 * pairs.front_height_cm
    used = audit.loc[audit.same_second, ["top_area_cm2", *ADDED]].to_numpy()
    require((np.isfinite(used) & (used > 0)).all(), "Missing or nonpositive geometry")
    return x.join(audit[list(ADDED)])


@contextmanager
def lock_run(output):
    lock = output / ".e9-training.lock"
    with lock.open("x", encoding="utf-8") as file:
        file.write(datetime.now(KST).isoformat())
    try:
        yield
    finally:
        lock.unlink()


def save_design(path, x, meta):
    arrays = dict(
        X=x.to_numpy(), feature_names=x.columns.to_numpy(dtype=str),
        manifest_row_id=x.index.to_numpy(dtype=np.int64), split=meta.split.to_numpy(dtype=str),
        y=meta[TARGET].to_numpy(), survey_date=meta.survey_date.dt.strftime("%Y-%m-%d").to_numpy(dtype=str),
        in_primary=meta.in_primary.to_numpy(), sample_weight=meta.train_sample_weight.to_numpy(),
    )
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            for name, array in arrays.items():
                np.testing.assert_array_equal(saved[name], array)
        return
    temp = path.with_suffix(".writing")
    with temp.open("wb") as file:
        np.savez_compressed(file, **arrays)
    temp.replace(path)


def cohort_wide(audit, meta):
    names = (
        ("e5", pd.Series(True, index=meta.index)), ("key_matched", audit.front_features_eligible.eq(True)),
        ("same_second", audit.same_second), ("review", audit.cohort_status.eq("review")),
        ("primary", audit.in_primary),
    )
    info = {}
    for name, mask in names:
        info[name] = {}
        for split in SPLITS:
            part = meta.loc[mask & meta.split.eq(split)]
            info[name][split] = {
                "n": len(part), "beds": int(part.bed_name.nunique()),
                "before": int(part.period.eq(PERIODS[0]).sum()), "on": int(part.period.eq(PERIODS[1]).sum()),
            }
    return info


def set_weights(meta):
    meta["train_sample_weight"] = np.nan
    for period, share in TRAIN_SHARES.items():
        mask = meta.split.eq("train") & meta.period.eq(period)
        meta.loc[mask, "train_sample_weight"] = EXPECTED_PRIMARY["train"] * share / mask.sum()
        np.testing.assert_allclose(meta.loc[mask, "train_sample_weight"].sum(), EXPECTED_PRIMARY["train"] * share)
    np.testing.assert_allclose(meta.train_sample_weight.mean(), 1)


def predict(x, meta, records, columns, models):
    pred = meta.loc[meta.split.isin(["valid", "test"])].copy()
    for tag, names in columns.items():
        pool = Pool(x.loc[pred.index, names])
        seed_cols = []
        for record in records:
            spec = record["specification"]
            if spec["tag"] != tag:
                continue
            model = CatBoostRegressor()
            model.load_model(str(models / record["model"]))
            require(model.feature_names_ == names, "Model feature order changed")
            key = f"pred_{tag}_{spec['seed']}"
            pred[key] = model.predict(pool)
            seed_cols.append(key)
        require(len(seed_cols) == 3 and np.isfinite(pred[seed_cols].to_numpy()).all(),
                "Expected three finite seed predictions per model")
        pred[f"pred_{tag}"] = pred[seed_cols].mean(axis=1)
        pred[f"abs_error_{tag}"] = pred[f"pred_{tag}"].sub(pred[TARGET]).abs()
    pred["delta_abs_error_305_minus_303"] = pred.abs_error_top_front_305 - pred.abs_error_top_303
    return pred


def summarize(pred, records, score):
    valid = pred.loc[pred.split.eq("valid")]
    wide = pred.loc[pred.split.eq("test")]
    primary = wide.loc[wide.in_primary]
    review = wide.loc[~wide.in_primary]
    require(tuple(map(len, (valid, primary, wide, review))) == (64, 61, 81, 20), "Evaluation counts changed")

    def comparison(rows):
        result = {tag: score(rows[TARGET], rows[f"pred_{tag}"]) for tag in CONFIGS}
        result["delta_mae"] = float(rows.delta_abs_error_305_minus_303.mean())
        np.testing.assert_allclose(result["delta_mae"], result[CONFIGS[1]]["mae"] - result[CONFIGS[0]]["mae"])
        result["beds"] = int(rows.bed_name.nunique())
        return result

    metrics = {}
    for label, rows in (("validation", valid), ("primary", primary), ("auxiliary", wide), ("review_only", review)):
        metrics[label] = {"전체": comparison(rows)}
        for period in PERIODS:
            period_rows = rows.loc[rows.period.eq(period)]
            if len(period_rows):
                metrics[label][period] = comparison(period_rows)
    seed = []
    for record in records:
        spec = record["specification"]
        tag, number = spec["tag"], spec["seed"]
        col = f"pred_{tag}_{number}"
        seed.append(dict(
            tag=tag, seed=number, features=len(spec["columns"]), trees=record["trees"], seconds=record["seconds"],
            validation=score(valid[TARGET], valid[col]), primary=score(primary[TARGET], primary[col]),
            auxiliary=score(wide[TARGET], wide[col]),
        ))
    per_bed = [
        dict(cohort=cohort, bed=bed, **comparison(rows))
        for cohort, selected in (("primary", primary), ("auxiliary", wide))
        for bed, rows in selected.groupby("bed_name", sort=False)
    ]
    return metrics, seed, per_bed


def write_csv(path, table):
    temp = path.with_suffix(".writing")
    table.to_csv(temp, encoding="utf-8-sig")
    temp.replace(path)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--output", type=Path, default=RESULTS)
    args.add_argument("--check-inputs", action="store_true")
    options = args.parse_args()
    helper = runpy.run_path(str(E5_CODE))
    e5_receipt = E5_RESULTS / "E5_실행기록.json"
    e5 = helper["read_json"](e5_receipt)
    require(e5["complete"] and e5["catboost"] == catboost.__version__, "E5 settings could not be reproduced")
    paths = {
        "e5_code": E5_CODE, "e5_receipt": e5_receipt,
        "e5_design": E5_RESULTS / e5["outputs"]["design"]["path"],
        "e5_predictions": E5_RESULTS / e5["outputs"]["predictions"]["path"],
        "top_manifest": TOP_MANIFEST, "cam2_audit": CAM2 / "06_cam2_pair_audit.csv",
        "cam2_features": CAM2 / "02_A_step_survey_features_cam2.xlsx",
    }
    sha256 = helper["sha256"]
    sources = {name: {"path": str(path), "sha256": sha256(path)} for name, path in paths.items()}
    for name in ("design", "predictions"):
        require(sources[f"e5_{name}"]["sha256"] == e5["outputs"][name]["sha256"], f"E5 {name} hash mismatch")
    x, meta = load_e5(paths, helper, e5)
    audit = select_pairs(x, meta, paths, helper["read_csv"])
    x = verify_front_and_add(x, meta, audit, paths["cam2_features"])
    info = cohort_wide(audit, meta)
    print(json.dumps(info, ensure_ascii=False), flush=True)
    meta = meta.drop(columns="pred_cnn").join(audit[[
        "slot_name", "front_timestamp", "in_primary", "front_pair_status", "front_identity_review",
        "front_review_source", "front_crop_qc_status", "front_feature_reason", "front_record_id",
        "front_scale_qc", "front_scale_verified", "top_area_cm2",
        "archived_front_area_height_product_cm3", *ADDED,
    ]])
    data = meta.loc[audit.in_primary | audit.in_auxiliary_test].copy()
    x = x.loc[data.index]
    set_weights(data)
    if options.check_inputs:
        print("Input checks passed. No files written.", flush=True)
        return

    output = options.output
    output.mkdir(parents=True, exist_ok=True)
    with lock_run(output):
        evidence = output / "재현자료"
        models = evidence / "모델"
        models.mkdir(parents=True, exist_ok=True)
        design = evidence / "E9_학습입력.npz"
        save_design(design, x, data)
        columns = dict(zip(CONFIGS, (x.columns[:-len(ADDED)].tolist(), x.columns.tolist())))
        primary = data.in_primary
        records = helper["fit_models"](
            x.loc[primary], data.loc[primary], columns, e5["params"], models, sha256(design),
        )
        require(len(records) == 6, "Expected six fitted models")
        pred = predict(x, data, records, columns, models)
        metrics, seed, per_bed = summarize(pred, records, helper["metrics"])
        outputs = {
            "design": design,
            "test_predictions": output / "E9_테스트_개별예측.csv",
            "validation_predictions": evidence / "E9_검증_개별예측.csv",
            "pair_audit": output / "E9_매칭감사.csv",
        }
        write_csv(outputs["test_predictions"], pred.loc[pred.split.eq("test")].drop(columns="train_sample_weight"))
        write_csv(outputs["validation_predictions"], pred.loc[pred.split.eq("valid")].drop(columns="train_sample_weight"))
        write_csv(outputs["pair_audit"], audit)
        receipt = dict(
            complete=True, finished_at=datetime.now(KST).isoformat(), script_sha256=sha256(Path(__file__)),
            model_fits=len(records), model_records=records, catboost=catboost.__version__,
            params=e5["params"], random_seeds=e5["random_seeds"], train_period_shares=TRAIN_SHARES,
            cohorts=info, coverage={"primary": 61 / 268, "auxiliary": 81 / 268},
            configs=[dict(tag=tag, feature_count=len(names), label=LABELS[tag]) for tag, names in columns.items()],
            metrics=metrics, seed_results=seed, per_bed=per_bed, sources=sources,
            outputs={name: {"path": str(path.relative_to(output)), "sha256": sha256(path)}
                     for name, path in outputs.items()},
        )
        helper["write_json"](output / RECEIPT, receipt)
        print(json.dumps({name: metrics[name]["전체"] for name in ("primary", "auxiliary")},
                         ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
