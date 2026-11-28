"""Reproduce MVA Figures 10, 11 and S10 from the saved E5 evaluation."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
E5 = HERE.parents[1] / "evaluation" / "data" / "mva" / "e5"
WORK = HERE.parent / "reproduced" / "regression"

import argparse
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, EFstrType
from PIL import Image
from regression_plotting import scatter_figure, set_style, stage_figure

ID = "manifest_row_id"
MODELS = {
    "cnn": "Baseline CNN",
    "direct": "Direct",
    "stacking": "Direct Stacking",
    "residual": "Residual",
    "blend": "50:50 Blend",
}
FIGURE_MODELS = {
    "cnn": "Baseline CNN", "direct": "Direct", "residual": "Residual", "blend": "50:50 blend",
}

# Display names from Figure 10 embedded in the v8 manuscript.
IMPORTANCE_LABELS = {
    "pred_weight_cnn": "CNN-predicted\nfresh weight",
    "cnn_pred_weight_current": "CNN_pred_weight\n_current",
    "history_max_lead_days": "History max lead\ndays",
    "history_days_span": "History duration\ndays",
    "daily_average_ec": "Daily average EC",
    "days_since_stage1_first": "Days since stage1\nfirst",
    "days_since_stage2_first": "Days since stage2\nfirst",
    "history_n_obs": "History n obs",
    "capped_gdd_cum": "Cumulative\ncapped GDD",
    "water_air_gap_day": "Daytime water-air\ntemperature difference",
    "perimeter_px_history_mean": "Perimeter\nhistory mean",
    "water_air_gap_day_abs": "Absolute daytime\nwater-air temperature\ndifference",
    "cnn_pred_weight_delta_7d": "CNN_pred_weight\n_delta_7d",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_input(run, key):
    receipt = run["outputs"][key]
    path = E5 / receipt["path"]
    if digest(path) != receipt["sha256"]:
        raise ValueError(f"E5 input hash failed for {path}")
    return path


def read_test(run):
    predictions = pd.read_csv(verified_input(run, "predictions"), float_precision="round_trip")
    predictions = predictions.set_index(ID, verify_integrity=True)
    with np.load(verified_input(run, "design"), allow_pickle=False) as design:
        ids = design[ID]
        stage_index = design["feature_names"].tolist().index("cnn_pred_stage")
        stages = design["X"][:, stage_index]
        assert np.array_equal(predictions.index, ids)
        assert np.array_equal(predictions.split, design["split"])
        assert np.array_equal(predictions.fresh_weight_g, design["y"])
        np.testing.assert_allclose(predictions.pred_cnn, design["base_prediction"], rtol=0, atol=1e-10)
        assert np.isin(stages, np.arange(5)).all()
        predictions["cnn_pred_stage"] = stages.astype(int)
    test = predictions.loc[predictions.split.eq("test")].sort_index()
    assert len(test) == 268
    np.testing.assert_allclose(test.pred_blend, (test.pred_stacking + test.pred_residual)/2,
                               rtol=0, atol=1e-10)
    return test


def metrics(observed, prediction):
    error = prediction - observed
    sse = np.dot(error, error)
    centred = observed - observed.mean()
    return {
        "n": len(error),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(sse/len(error))),
        "r2": float(1-sse/np.dot(centred, centred)),
        "median_error": float(np.median(error)),
        "min_error": float(error.min()),
        "max_error": float(error.max()),
    }


def prediction_summaries(test, run):
    observed = test.fresh_weight_g.to_numpy()
    rows = {}
    for tag in MODELS:
        rows[tag] = metrics(observed, test[f"pred_{tag}"].to_numpy())
        for key in ("n", "mae", "rmse", "r2"):
            np.testing.assert_allclose(rows[tag][key], run["metrics"]["test"]["전체"][tag][key],
                                       rtol=0, atol=1e-10)
    long = pd.concat([
        pd.DataFrame({
            ID: test.index, "Model": label, "cnn_pred_stage": test.cnn_pred_stage.to_numpy(),
            "y_true": observed, "prediction": test[f"pred_{tag}"].to_numpy(),
        })
        for tag, label in FIGURE_MODELS.items()
    ], ignore_index=True)
    long["error_g"] = long.prediction - long.y_true
    by_stage = pd.DataFrame([
        {"Model": label, "cnn_pred_stage": int(stage),
         **metrics(part.y_true.to_numpy(), part.prediction.to_numpy())}
        for (label, stage), part in long.groupby(["Model", "cnn_pred_stage"], sort=False)
    ])
    expected = [10, 14, 98, 75, 71]
    for label, grouped in by_stage.groupby("Model"):
        assert grouped.sort_values("cnn_pred_stage").n.to_list() == expected, label
    return rows, long, by_stage


def stacking_importance(run):
    model_root = E5 / "models"
    seeds = [row for row in run["seed_results"] if row["tag"] == "stacking"]
    assert [row["seed"] for row in seeds] == run["random_seeds"]
    names = [row["column"] for row in run["feature_catalog"] if row["used"]["stacking"]]
    assert len(names) == 303
    importance = pd.DataFrame({"feature": names})
    for row in seeds:
        path = model_root / row["model"]
        assert digest(path) == row["model_sha256"]
        model = CatBoostRegressor()
        model.load_model(str(path))
        assert model.feature_names_ == names
        values = model.get_feature_importance(type=EFstrType.PredictionValuesChange)
        np.testing.assert_allclose(values.sum(), 100.0, rtol=0, atol=1e-8)
        importance[f"seed_{row['seed']}"] = values
    importance["mean_pct"] = importance.iloc[:, 1:].mean(axis=1)
    importance = importance.sort_values("mean_pct", ascending=False, kind="stable")
    top = importance.head(13).copy()
    assert set(top.feature) == IMPORTANCE_LABELS.keys()
    top["paper_label"] = top.feature.map(IMPORTANCE_LABELS)
    return importance, top


def plot_figure_10(top, path):
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 14, "axes.labelsize": 16,
        "axes.linewidth": 0.8,
    }):
        fig, ax = plt.subplots(figsize=(13, 5.7))
        fig.subplots_adjust(left=0.068, right=0.985, bottom=0.405, top=0.95)
        x = np.arange(len(top))
        bars = ax.bar(x, top.mean_pct, width=0.70, color="#3E808A", edgecolor="white", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#68757D")
        ax.set_xticks(x, top.paper_label, rotation=48, ha="right", rotation_mode="anchor", fontsize=14)
        ax.tick_params(axis="x", length=0, pad=8)
        ax.set_ylabel("Mean feature importance (%)")
        ax.set(xlim=(-0.65, len(top)-0.35), ylim=(0, 15), yticks=np.arange(0, 15, 2))
        for bar, value in zip(bars, top.mean_pct):
            ax.annotate(f"{value:.2f}", (bar.get_x()+bar.get_width()/2, value), xytext=(0, 5),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=12, color="#304750")
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        for label in [*ax.get_xticklabels(), *ax.get_yticklabels(), ax.yaxis.label, *ax.texts]:
            bounds = label.get_window_extent(r)
            assert bounds.x0 >= 0 and bounds.y0 >= 0, label.get_text()
            assert bounds.x1 <= fig.bbox.width and bounds.y1 <= fig.bbox.height, label.get_text()
        fig.savefig(path, dpi=600, facecolor="white")
        plt.close(fig)


def review_s6():
    old = pd.read_csv(HERE / "Figure_S06_daily.csv").set_index("date")
    new = pd.read_csv(E5 / "daily_environment.csv").set_index("date")
    new = new.reindex(old.index)
    fields = ["capped_gdd_day", "heat_degree_hours_28", "vpd_hours_ratio_1_8", "water_air_gap_day"]
    assert new[fields].notna().all().all()
    delta = (old[fields] - new[fields]).abs().max().to_dict()
    delta["cumulative_capped_gdd"] = float((old.capped_gdd_day.cumsum()-new.capped_gdd_day.cumsum()).abs().max())
    return {"plotted_days": len(old), "max_absolute_difference": delta}


def check_image(path):
    with Image.open(path) as image:
        assert image.format == "PNG"
        assert all(abs(value-600) < 0.1 for value in image.info["dpi"])
        result = {"pixels": image.size, "dpi": list(image.info["dpi"]), "sha256": digest(path)}
    return result


def main(figure=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORK)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    run = json.loads((E5 / "run.json").read_text(encoding="utf-8"))
    assert run["complete"] and run["model_fits"] == 18
    test = read_test(run)
    table, long, by_stage = prediction_summaries(test, run)
    paths = {
        "10": output / "Figure 10.png",
        "11": output / "Figure 11.png",
        "S10": output / "Figure S10.png",
    }
    targets = tuple(paths) if figure is None else (figure,)
    if any(paths[target].exists() for target in targets):
        raise FileExistsError("Choose a new output directory.")
    importance, top = stacking_importance(run)
    if "10" in targets:
        plot_figure_10(top, paths["10"])
    with plt.rc_context():
        set_style()
        if "11" in targets:
            stage_figure(long, by_stage, paths["11"])
        if "S10" in targets:
            scatter_figure(long, paths["S10"])
    review = {paths[target].name: check_image(paths[target]) for target in targets}
    importance.to_csv(output / "Figure 10_importance_303.csv", index=False, encoding="utf-8-sig")
    by_stage.to_csv(output / "Figure 11_stage_metrics.csv", index=False, encoding="utf-8-sig")
    record = {
        "table6": table, "figure10": top.to_dict("records"),
        "figure11": by_stage.to_dict("records"), "figure_s6": review_s6(), "figures": review,
        "source_e5": str(E5), "source_e5_run_sha256": digest(E5 / "run.json"),
        "model_parameters": run["params"], "seeds": run["random_seeds"],
    }
    (output / "regression_revision_evidence.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(json.dumps({"output": str(output), "figures": review, "n_test": len(test),
                      "modes": list(MODELS), "top_13_total_pct": float(top.mean_pct.sum())},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
