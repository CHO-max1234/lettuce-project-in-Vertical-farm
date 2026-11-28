"""Train the E5 regressors on the manuscript feature sets and write reproducible results.

Run with the September image_env_new Python. Use --check-inputs for a read-only audit.
"""
from __future__ import annotations

from pathlib import Path

STUDY = Path(r"D:\Googledrive\양상추 분류모델")
RESULTS = (
    STUDY / "관련논문" / "8안(Machine vision and application용 수정)" / "추가 실험"
    / "2. 특징군과 회귀 표" / "E5"
)
SOURCE = Path(r"D:\Googledrive\newfolder\양상추사진\양상추_테라웨이브")
SEPTEMBER = (
    SOURCE / "전처리,모델 성능개선" / "260915_0925_5. 분류와 회귀, 수확판단"
    / "3. C-step direct&residual regression"
)
PREP = SEPTEMBER / "3. 학습용 데이터 생성"
FROZEN = PREP / "02_454columns"
ASSEMBLY = SEPTEMBER / "1. 데이터 생성 및 병합"
PREVIOUS_RUN = SEPTEMBER / "4. 학습,평가,비교,시각화"
SENSORS = (
    SOURCE / "정면 윗면 통합분석" / "6. late fusion을 위한 이미지 전처리"
    / "1. cam0-cam1 병합" / "1. minute, hourly, daily"
)
MINUTES = SENSORS / "1. minute매칭_env_minute_clean_0319_0504.xlsx"
HOURS = SENSORS / "2. hourly매칭_env_hourly_summary_0319_0504.xlsx"
APPENDIX = RESULTS.parents[2] / "Lettuce harvest decision_submaterial_final_Yeonjincho.docx"

import argparse
import hashlib
import json
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from itertools import product
from time import perf_counter

import catboost
from catboost import CatBoostRegressor, Pool
import numpy as np
import pandas as pd
from tqdm import tqdm

ID = "manifest_row_id"
TARGET = "fresh_weight_g"
BASE = "pred_weight_cnn"
SPLITS = {"train": 801, "valid": 219, "test": 268}
SEEDS = (260725, 260726, 260727)
MAY4 = pd.Timestamp("2026-05-04")
KST = timezone(timedelta(hours=9))
IMAGE_25 = (
    "roi_area_px", "area_cm2", "perimeter_px", "circularity", "solidity", "curvature",
    "aspect_ratio", "bottom_flatness", "radial_min", "radial_max_min_ratio",
    "brightness_mean", "dark_ratio", "grad_std", "inner_ratio_30", "inner_ratio_50",
    "ridge_circularity", "ridge_std_r", "ridge_mean_r", "angular_cv", "blur_score",
    "upper_area_px", "lower_area_px", "upper_lower_area_ratio", "upper_circularity",
    "upper_edge_density",
)
IMAGE_EXTRA = ("crop_aspect_ratio", "bbox_aspect_ratio", "mask_fill_ratio", "seg_area")
CURRENT_STAGE = ("cnn_pred_stage", "cnn_expected_stage", "cnn_max_prob", "cnn_entropy",
                 *(f"cnn_p{i}" for i in range(5)))
ENV_DEFINITIONS = {
    "capped_gdd_cum": "센서 관측 시작부터 직전 완료일까지 capped GDD의 누적합",
    "capped_gdd_day": "직전 완료일 max(min(분 관측의 일평균 기온, 23) − 5, 0)",
    "past_7d_capped_gdd_sum": "촬영일 직전 7일 중 관측 가능한 날의 capped GDD 합",
    "heat_hours_28_ratio": "직전 완료일 유효 시간 중 시간평균 기온 >28°C 비율",
    "heat_degree_hours_28": "직전 완료일 유효 시간의 max(시간평균 기온 − 28, 0) 합",
    "vpd_hours_ratio_1_8": "직전 완료일 유효 시간 중 시간평균 VPD ≥1.8 kPa 비율",
    "vpd_degree_hours_1_8": "직전 완료일 유효 시간의 max(시간평균 VPD − 1.8, 0) 합",
    "hot_dry_load_28_1_8": "직전 완료일 같은 시간의 기온 초과량 × VPD 초과량을 합산",
    "past_7d_hot_dry_load_sum": "촬영일 직전 7일 중 관측 가능한 날의 복합 부하 합",
    "daily_average_ec": "직전 완료일 유효 분 관측의 평균 EC (mS/cm)",
    "water_air_gap_day": "직전 완료일 주간 유효 분 관측의 평균 수온 − 평균 기온 (°C)",
    "water_air_gap_day_abs": "직전 완료일 주간 평균 수온−기온 차이의 절댓값 (°C)",
}
ENV_12 = tuple(ENV_DEFINITIONS)
CASES = (
    ("current", "현재 정보", 163),
    ("current_env", "현재 + 환경", 175),
    ("current_history", "현재 + 영상·추적 이력", 291),
    ("stacking", "현재 + 환경 + 영상·추적 이력", 303),
    ("direct", "Direct", 302),
    ("residual", "Residual", 302),
)
BEFORE_TAGS = {
    "before_stacking": "454columns_direct_stacking",
    "before_direct": "454columns_direct",
    "before_residual": "454columns_residual",
    "before_blend": "454columns_blend50",
}
PERIODS = ("전체", "5월 4일 이전", "5월 4일 당일")
RESULT_JSON = "E5_실행기록.json"
PREDICT_CSV = "E5_행별예측.csv"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path, **options):
    return pd.read_csv(path, float_precision="round_trip", low_memory=False, **options)


def sha256(path):
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_text(data):
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)


def write_json(path, data):
    temp = path.with_suffix(".writing")
    temp.write_text(json_text(data) + "\n", encoding="utf-8")
    temp.replace(path)


@contextmanager
def lock_run(output):
    lock = output / ".e5-training.lock"
    with lock.open("x", encoding="utf-8") as file:
        file.write(datetime.now(KST).isoformat())
    try:
        yield
    finally:
        lock.unlink()


def prepare_environment(metadata):
    """Apply Table S2 to the archived minute readings and valid hourly summaries."""
    minute = pd.read_excel(MINUTES, sheet_name="env_minute_clean", usecols=[
        "env_minute_key", "temperature_avg", "water_temp_avg", "ec_avg",
    ])
    hours = pd.read_excel(HOURS, sheet_name="env_hourly_summary", usecols=[
        "env_hour_key", "date", "daynight_label", "stress_incomplete_hour",
        "temperature_mean", "vpd_mean",
    ])
    assert not minute.env_minute_key.duplicated().any()
    assert not hours.env_hour_key.duplicated().any()
    minute["date"] = minute.env_minute_key.dt.normalize()
    minute["hour"] = minute.env_minute_key.dt.floor("h")
    schedule = hours.set_index("env_hour_key")["daynight_label"]
    assert minute.hour.isin(schedule.index).all()
    daily = minute.groupby("date").agg(
        air_mean=("temperature_avg", "mean"), daily_average_ec=("ec_avg", "mean"),
        minute_n=("env_minute_key", "size"),
    )
    day = minute.loc[minute.hour.map(schedule).eq("주간")].groupby("date")
    daily["water_air_gap_day"] = day.water_temp_avg.mean() - day.temperature_avg.mean()
    daily["water_air_gap_day_abs"] = daily.water_air_gap_day.abs()
    daily["capped_gdd_day"] = (daily.air_mean.clip(upper=23) - 5).clip(lower=0)
    daily["capped_gdd_cum"] = daily.capped_gdd_day.cumsum()

    valid = hours.loc[hours.stress_incomplete_hour.eq(False), ["date", "temperature_mean", "vpd_mean"]].copy()
    assert valid[["temperature_mean", "vpd_mean"]].notna().all().all()
    valid["heat_hours_28_ratio"] = valid.temperature_mean.gt(28)
    valid["heat_degree_hours_28"] = (valid.temperature_mean - 28).clip(lower=0)
    valid["vpd_hours_ratio_1_8"] = valid.vpd_mean.ge(1.8)
    valid["vpd_degree_hours_1_8"] = (valid.vpd_mean - 1.8).clip(lower=0)
    valid["hot_dry_load_28_1_8"] = valid.heat_degree_hours_28 * valid.vpd_degree_hours_1_8
    hourly_aggregates = valid.groupby("date").agg({
        "heat_hours_28_ratio": "mean", "heat_degree_hours_28": "sum",
        "vpd_hours_ratio_1_8": "mean", "vpd_degree_hours_1_8": "sum",
        "hot_dry_load_28_1_8": "sum", "temperature_mean": "size",
    }).rename(columns={"temperature_mean": "valid_hour_n"})
    daily = daily.join(hourly_aggregates)
    assert daily.index.equals(pd.date_range(daily.index.min(), daily.index.max()))
    assert daily.notna().all().all()

    lookup = pd.DataFrame(index=pd.DatetimeIndex(metadata.prediction_cutoff.dt.normalize().unique()))
    previous_day = lookup.index - pd.Timedelta(days=1)
    for name in ENV_12:
        if name in daily:
            lookup[name] = daily[name].reindex(previous_day).to_numpy()
    for dest, source in (
        ("past_7d_capped_gdd_sum", "capped_gdd_day"),
        ("past_7d_hot_dry_load_sum", "hot_dry_load_28_1_8"),
    ):
        lookup[dest] = [
            daily.loc[(daily.index >= day - pd.Timedelta(days=7)) & (daily.index < day), source].sum(min_count=1)
            for day in lookup.index
        ]
    previous_available = previous_day.isin(daily.index)
    lookup["env_daily_source_date"] = previous_day.where(previous_available, pd.NaT)
    lookup["env_observed_days_7d"] = [
        int(((daily.index >= day - pd.Timedelta(days=7)) & (daily.index < day)).sum())
        for day in lookup.index
    ]
    row_environment = lookup.loc[metadata.prediction_cutoff.dt.normalize()].set_axis(metadata.index)
    assert (row_environment.env_daily_source_date.dropna() <
            metadata.loc[row_environment.env_daily_source_date.notna(), "prediction_cutoff"].dt.normalize()).all()
    return row_environment, daily


def input_files():
    return {
        "september_config": PREP / "training_evaluation_contract.json",
        "september_completion": PREP / "DATA_PREPARATION_COMPLETE.json",
        "features": FROZEN / "feature_lists_454columns.json",
        "groups": FROZEN / "ablation_groups_454columns.json",
        "schema": FROZEN / "feature_schema_454columns.csv",
        **{split: FROZEN / f"{split}_454columns.npz" for split in SPLITS},
        "metadata": PREP / "00_common" / "all_rows_metadata.csv",
        "top_manifest": ASSEMBLY / "01. 기준자료" / "current_manifest.csv",
        "lineage": ASSEMBLY / "05. 최종병합 및 검증" / "row_lineage_and_cutoff.csv",
        "recomputed_cnn": ASSEMBLY / "04. 과거정보" / "current_A_replay.csv",
        "minute_sensor": MINUTES,
        "hourly_sensor": HOURS,
        "appendix": APPENDIX,
        "before_predictions": PREVIOUS_RUN / "current_predictions.csv",
    }


def prepare_inputs(files, hashes):
    receipt = read_json(files["september_completion"])
    for key in ("features", "groups", "schema", "metadata", *SPLITS):
        relative = str(files[key].relative_to(PREP))
        assert hashes[key] == receipt["output_sha256"][relative], f"Source changed: {files[key]}"
    groups = read_json(files["groups"])
    old_columns = read_json(files["features"])["direct"]
    assert set(old_columns) == set().union(*map(set, groups.values()))
    assert len(old_columns) == 310 and sum(map(len, groups.values())) == 310
    orig = read_csv(files["metadata"]).set_index(ID, verify_integrity=True)
    raw = read_csv(files["top_manifest"], usecols=[
        ID, "cam_source", "roi_area_px", "mask_area_px", *set(IMAGE_25) - {"roi_area_px"},
    ]).set_index(ID, verify_integrity=True)
    lineage = read_csv(files["lineage"]).set_index(ID, verify_integrity=True)
    assert set(orig.index) == set(raw.index) == set(lineage.index)
    assert set(raw.cam_source) == {"cam0", "cam1"}
    raw = raw.reindex(orig.index)
    assert raw.roi_area_px.equals(raw.mask_area_px)
    orig["prediction_cutoff"] = pd.to_datetime(orig.prediction_cutoff)
    orig["survey_date"] = pd.to_datetime(orig.survey_date.astype(int).astype(str), format="%y%m%d")
    assert orig.survey_date.le(MAY4).all()
    orig["period"] = np.where(orig.survey_date.lt(MAY4), PERIODS[1], PERIODS[2])
    assert orig.groupby("bed_name").split.nunique().eq(1).all()
    assert orig.groupby("stable_plant_key").split.nunique().eq(1).all()
    assert pd.to_datetime(lineage.prediction_cutoff).reindex(orig.index).equals(orig.prediction_cutoff)
    assert pd.to_datetime(lineage.history_max_timestamp).reindex(orig.index).le(orig.prediction_cutoff).all()

    frames = []
    for split, n in SPLITS.items():
        with np.load(files[split], allow_pickle=False) as pack:
            ids = pd.Index(pack[ID].astype(int), name=ID)
            assert ids.is_unique and len(ids) == n
            assert set(ids) == set(orig.index[orig.split.eq(split)])
            assert pack["feature_names"].tolist() == old_columns
            np.testing.assert_array_equal(orig.loc[ids, TARGET], pack["y"])
            np.testing.assert_array_equal(orig.loc[ids, BASE], pack["base_prediction"])
            if split == "train":
                np.testing.assert_array_equal(orig.loc[ids, "train_sample_weight"], pack["sample_weight"])
            frames.append(pd.DataFrame(pack["X"], index=ids, columns=old_columns))
    old_x = pd.concat(frames, verify_integrity=True)
    meta = orig.reindex(old_x.index)
    assert meta.loc[meta.split.eq("train"), "prediction_is_oof"].eq(True).all()
    assert meta.loc[meta.split.ne("train"), "prediction_is_oof"].eq(False).all()
    np.testing.assert_allclose(
        meta.loc[meta.split.eq("train")].groupby("period").train_sample_weight.sum().reindex(PERIODS[1:]),
        np.array([0.4, 0.6]) * SPLITS["train"],
        rtol=0, atol=1e-10,
    )

    # S3 first uses an observed Stage 3. The older value is the Stage >=3 fallback.
    stage3 = old_x["days_since_stage3_first"].combine_first(old_x["days_since_stage3"])
    corrected = int((stage3.fillna(-1) != old_x.days_since_stage3.fillna(-1)).sum())
    replay = read_csv(files["recomputed_cnn"]).set_index(ID, verify_integrity=True).reindex(meta.index)
    np.testing.assert_allclose(old_x.cnn_pred_weight_current, replay.recomputed_pred_weight_cnn, rtol=0, atol=1e-10)
    np.testing.assert_allclose(meta[BASE], replay.pred_weight_cnn, rtol=0, atol=1e-10)
    environment, daily = prepare_environment(meta)
    encoded = (
        old_x.drop(columns=[*groups["environment"], *IMAGE_EXTRA])
        .rename(columns={"mask_area_px": "roi_area_px"})
        .assign(days_since_stage3=stage3)
    )
    np.testing.assert_allclose(encoded[list(IMAGE_25)], raw.reindex(meta.index)[list(IMAGE_25)], rtol=0, atol=1e-10)
    x = pd.concat([encoded, environment[list(ENV_12)], meta[[BASE]]], axis=1, verify_integrity=True)
    assert x.shape == (1288, 303) and not np.isinf(x.to_numpy()).any()
    feature_groups = {
        "현재 영상": set(IMAGE_25),
        "현재 임베딩": set(groups["current_embedding_128"]),
        "현재 단계 CNN": set(CURRENT_STAGE),
        "영상 이력": set(groups["image_history"]),
        "임베딩 이력": set(groups["embedding_history"]),
        "CNN 이력": set(groups["cnn_current_or_history"]) - set(CURRENT_STAGE),
        "추적·시간": set(groups["tracking_time"]),
        "환경": set(ENV_12),
        "현재 생체중 CNN": {BASE},
    }
    counts = [len(cols) for cols in feature_groups.values()]
    assert counts == [25, 128, 9, 89, 11, 17, 11, 12, 1]
    assert set(x.columns) == set().union(*feature_groups.values())
    meta = meta.join(environment[["env_daily_source_date", "env_observed_days_7d"]])
    audit = {
        "counts": dict(zip(feature_groups, counts)),
        "split_by_date": {s: meta.loc[meta.split.eq(s), "period"].value_counts().to_dict() for s in SPLITS},
        "stage3_changed_rows": corrected,
        "roi_matches_old_mask_rows": len(raw),
        "environment_source_days": [str(daily.index.min().date()), str(daily.index.max().date())],
        "minute_readings": int(daily.minute_n.sum()),
        "valid_hourly_readings": int(daily.valid_hour_n.sum()),
        "no_prior_environment_rows": int(meta.env_daily_source_date.isna().sum()),
        "current_cnn_replay_max_difference_g": float(abs(replay.recomputed_pred_weight_cnn - meta[BASE]).max()),
    }
    return x, meta, feature_groups, daily, audit


def case_features(x, groups):
    current = set().union(*(cols for group, cols in groups.items() if group.startswith("현재")))
    env, history = groups["환경"], set(x.columns) - current - groups["환경"]
    selections = [
        current, current | env, current | history, set(x.columns),
        set(x.columns) - {BASE}, set(x.columns) - {BASE},
    ]
    columns = {tag: [name for name in x if name in selected]
               for (tag, _, count), selected in zip(CASES, selections) if len(selected) == count}
    assert len(columns) == len(CASES)
    return columns


def save_design(directory, x, meta, daily):
    path = directory / "E5_학습입력.npz"
    temp = path.with_suffix(".writing")
    with temp.open("wb") as file:
        np.savez_compressed(
            file, X=x.to_numpy(), feature_names=x.columns.to_numpy(dtype=str),
            manifest_row_id=x.index.to_numpy(dtype=np.int64),
            split=meta.split.to_numpy(dtype=str), y=meta[TARGET].to_numpy(),
            base_prediction=meta[BASE].to_numpy(), sample_weight=meta.train_sample_weight.to_numpy(),
        )
    temp.replace(path)
    daily.to_csv(directory / "E5_환경_일별.csv", encoding="utf-8-sig", index_label="date")
    return path


def fit_models(x, meta, columns, params, model_folder, design_hash):
    train, valid = (meta.split.eq(split) for split in ("train", "valid"))
    progress = tqdm(total=len(columns) * len(SEEDS), desc="E5 CatBoost", mininterval=1)
    records = []
    with progress:
        for tag, names in columns.items():
            y = meta[TARGET] - meta[BASE] if tag == "residual" else meta[TARGET]
            train_pool = Pool(x.loc[train, names], y.loc[train], weight=meta.loc[train, "train_sample_weight"])
            valid_pool = Pool(x.loc[valid, names], y.loc[valid])
            for seed in SEEDS:
                progress.set_postfix_str(f"{tag} / {seed}")
                path = model_folder / f"{tag}_{seed}.cbm"
                sidecar = path.with_suffix(".json")
                specification = {"design_sha256": design_hash, "params": params, "seed": seed,
                                 "tag": tag, "columns": names, "catboost": catboost.__version__}
                if path.is_file() and sidecar.is_file():
                    record = read_json(sidecar)
                    if record["specification"] != specification or sha256(path) != record["model_sha256"]:
                        raise RuntimeError(f"Checkpoint does not match the current input: {path}")
                else:
                    start = perf_counter()
                    model = CatBoostRegressor(**params, random_seed=seed, verbose=False)
                    model.fit(train_pool, eval_set=valid_pool)
                    assert model.feature_names_ == names
                    temp = path.with_suffix(".writing")
                    model.save_model(str(temp), format="cbm")
                    temp.replace(path)
                    record = dict(specification=specification, seconds=perf_counter()-start,
                                  best_iteration=model.get_best_iteration(), trees=model.tree_count_,
                                  model=path.name, model_sha256=sha256(path))
                    write_json(sidecar, record)
                records.append(record)
                progress.update()
                tqdm.write(f"{tag} seed {seed}: {record['trees']} trees, {record['seconds']:.1f}s", file=progress.fp)
    return records


def load_before(path, meta):
    done = read_json(PREVIOUS_RUN / "TRAINING_COMPLETE.json")
    assert sha256(path) == done["outputs"][path.name]
    stored = read_csv(path)
    old = pd.DataFrame(index=meta.index)
    for new, tag in BEFORE_TAGS.items():
        saved = stored.loc[stored.tag.eq(tag)].set_index(ID, verify_integrity=True)
        assert set(saved.index) == set(meta.index)
        saved = saved.reindex(meta.index)
        assert saved.split.equals(meta.split)
        np.testing.assert_array_equal(saved.y_true, meta[TARGET])
        np.testing.assert_allclose(saved.base_prediction, meta[BASE], rtol=0, atol=1e-10)
        old[new] = saved.prediction
    np.testing.assert_allclose(old.before_blend, (old.before_stacking + old.before_residual)/2, rtol=0, atol=1e-10)
    return old


def predict_models(x, meta, columns, records, model_folder):
    prediction, seed_prediction = pd.DataFrame(index=x.index), pd.DataFrame(index=x.index)
    for tag, features in columns.items():
        pool = Pool(x[features])
        batch = []
        for record in (r for r in records if r["specification"]["tag"] == tag):
            model = CatBoostRegressor()
            model.load_model(str(model_folder / record["model"]))
            assert model.feature_names_ == features and model.tree_count_ == record["trees"]
            values = model.predict(pool)
            if tag == "residual":
                values += meta[BASE].to_numpy()
            seed_prediction[f"{tag}_{record['specification']['seed']}"] = values
            batch.append(values)
        assert len(batch) == len(SEEDS)
        prediction[tag] = np.stack(batch).mean(axis=0)
    prediction["blend"] = (prediction.stacking + prediction.residual) / 2
    assert np.isfinite(prediction.to_numpy()).all() and np.isfinite(seed_prediction.to_numpy()).all()
    return prediction, seed_prediction


def metrics(truth, prediction):
    error = prediction - truth
    squares = np.square(error).sum()
    spread = np.square(truth - truth.mean()).sum()
    return dict(n=len(truth), mae=float(np.abs(error).mean()), rmse=float(np.sqrt(squares/len(truth))),
                r2=float(1 - squares/spread) if spread else None)


def summarize(meta, predictions, seeds, records, columns):
    aggregate = {}
    for split, period in product(("valid", "test"), PERIODS):
        mask = meta.split.eq(split)
        if period != PERIODS[0]:
            mask &= meta.period.eq(period)
        aggregate.setdefault(split, {})[period] = {
            tag: metrics(meta.loc[mask, TARGET], predictions.loc[mask, tag]) for tag in predictions
        }
    seed_results = []
    for r in records:
        tag, seed = (r["specification"][key] for key in ("tag", "seed"))
        entry = {key: r[key] for key in ("seconds", "best_iteration", "trees", "model", "model_sha256")}
        entry.update(tag=tag, seed=seed, features=len(columns[tag]))
        for split in ("valid", "test"):
            mask = meta.split.eq(split)
            entry[split] = metrics(meta.loc[mask, TARGET], seeds.loc[mask, f"{tag}_{seed}"])
        seed_results.append(entry)

    effects = []
    test = meta.split.eq("test")
    error = predictions.sub(meta[TARGET], axis=0).abs()
    for from_tag, to_tag, label in (
        ("current", "current_env", "환경 추가 · 영상·추적 이력 미포함"),
        ("current_history", "stacking", "환경 추가 · 영상·추적 이력 포함"),
        ("current", "current_history", "영상·추적 이력 추가 · 환경 미포함"),
        ("current_env", "stacking", "영상·추적 이력 추가 · 환경 포함"),
    ):
        paired = error[to_tag] - error[from_tag]
        effects.append(dict(label=label, from_tag=from_tag, to_tag=to_tag, delta={
            period: float(paired[test & (meta.period.eq(period) if period != PERIODS[0] else test)].mean())
            for period in PERIODS
        }))
    return aggregate, seed_results, effects


def feature_catalog(x, meta, groups, columns, source_schema):
    definitions = read_csv(source_schema).set_index("final_column", verify_integrity=True)
    membership = {col: label for label, names in groups.items() for col in names}
    exceptions = {
        "roi_area_px": "현재 윗면 윤곽 면적. 9월 mask_area_px와 1,288행 값 동일",
        "days_since_stage3": "첫 Stage 3부터의 경과일. Stage 3 미관측 시 첫 Stage ≥3 사용",
        BASE: "현재 이미지의 A-step 저장 생체중 예측 (g). Stacking 입력 및 Residual 복원에 사용",
        "bottom_flatness": "저장된 윤곽 하단 15% y좌표 SD (px). Table S1의 수평 폭 비율과 정의 차이",
        "curvature": "저장된 외곽 둘레 / convex hull 둘레. Table S1의 각도 기반 설명과 정의 차이",
        "inner_ratio_30": "저장된 중심 30% 마스크 픽셀 / 윤곽 면적. Table S1의 Sato ridge와 정의 차이",
        "inner_ratio_50": "저장된 중심 50% 마스크 픽셀 / 윤곽 면적. Table S1의 Sato ridge와 정의 차이",
        "ridge_circularity": "저장된 외곽 반경 평균 / (반경 SD + 1). Table S1 식과 정의 차이",
        "ridge_std_r": "저장된 외곽 반경 SD (px). Table S1은 ridge 반경 정규화 설명",
        "ridge_mean_r": "저장된 외곽 반경 평균 (px). Table S1은 ridge 반경 정규화 설명",
        "angular_cv": "외곽 윤곽점 방향의 8구간 빈도 CV. 영상 이력에서도 같은 저장값 사용",
    }
    result = []
    for name in x:
        label = membership[name]
        definition = ENV_DEFINITIONS.get(name, exceptions.get(name))
        if definition is None:
            definition = definitions.at[name, "계산식"]
        result.append(dict(
            column=name, group=label,
            reference="Table S2" if label == "환경" else "Table S1" if label == "현재 영상"
            else "§2.5.3 / Table 2" if label in {"현재 임베딩", "현재 생체중 CNN"} else "Table S3",
            definition=definition,
            missing={s: float(x.loc[meta.split.eq(s), name].isna().mean()) for s in SPLITS},
            used={tag: int(name in names) for tag, names in columns.items()},
        ))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", action="store_true", help="Validate inputs without training or writing.")
    parser.add_argument("--output", type=Path, default=RESULTS, help="Existing E5 results directory.")
    args = parser.parse_args()
    files = input_files()
    hashes = {key: sha256(path) for key, path in files.items()}
    x, meta, groups, daily, audit = prepare_inputs(files, hashes)
    columns = case_features(x, groups)
    params = read_json(files["september_config"])
    assert params["split_counts"] == SPLITS and tuple(params["seeds"]) == SEEDS
    params = params["parameters"]
    expected = {
        "loss_function": "RMSE", "eval_metric": "MAE", "iterations": 4000, "depth": 6,
        "learning_rate": 0.02, "l2_leaf_reg": 5.0, "nan_mode": "Min", "od_type": "Iter",
        "od_wait": 250, "use_best_model": True,
    }
    assert all(params[name] == value for name, value in expected.items())
    audit["case_counts"] = {tag: len(values) for tag, values in columns.items()}
    print(json_text(audit), flush=True)
    if args.check_inputs:
        return

    output = args.output.resolve(strict=True)
    with lock_run(output):
        evidence = output / "재현자료"
        models = evidence / "models"
        models.mkdir(parents=True, exist_ok=True)
        design = save_design(evidence, x, meta, daily)
        design_hash = sha256(design)
        records = fit_models(x, meta, columns, params, models, design_hash)
        after, by_seed = predict_models(x, meta, columns, records, models)
        before = load_before(files["before_predictions"], meta)
        predictions = pd.concat([meta[BASE].rename("cnn"), after, before], axis=1)
        aggregate, seed_results, effects = summarize(meta, predictions, by_seed, records, columns)
        export_meta = meta[[
            "split", "period", "survey_date", "bed_name", "stable_plant_key", "prediction_cutoff",
            "env_daily_source_date", "env_observed_days_7d", TARGET,
        ]]
        pred_path = output / PREDICT_CSV
        csv_temp = pred_path.with_suffix(".writing")
        export_meta.join(predictions.add_prefix("pred_")).join(by_seed.add_prefix("pred_seed_")).to_csv(
            csv_temp, encoding="utf-8-sig", index_label=ID,
        )
        csv_temp.replace(pred_path)
        run = dict(
            complete=True, finished_at=datetime.now(KST).isoformat(), catboost=catboost.__version__,
            model_fits=len(records), split_counts=SPLITS, params=params, random_seeds=SEEDS,
            cases=[{"tag": tag, "label": label, "count": count} for tag, label, count in CASES],
            before_counts={"before_stacking": 311, "before_direct": 310, "before_residual": 310},
            input_audit=audit, metrics=aggregate, seed_results=seed_results, effects=effects,
            feature_catalog=feature_catalog(x, meta, groups, columns, files["schema"]),
            sources={k: dict(path=str(p), sha256=hashes[k]) for k, p in files.items()},
            outputs={
                "design": dict(path=str(design.relative_to(output)), sha256=design_hash),
                "predictions": dict(path=PREDICT_CSV, sha256=sha256(pred_path)),
            },
            script_sha256=sha256(Path(__file__)),
        )
        write_json(output / RESULT_JSON, run)
    print(json_text({"status": "COMPLETE", "models": len(records), "test": aggregate["test"]["전체"],
                     "output": str(output)}), flush=True)


if __name__ == "__main__":
    main()
