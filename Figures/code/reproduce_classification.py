"""Prepare manuscript Fig. 9, Figs. S4 and S5 from E07."""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]
OUTPUT = PACKAGE / "Figures" / "reproduced" / "classification"
E07 = PACKAGE / "evaluation" / "data" / "mva" / "e7"
CASES = PACKAGE / "Figures" / "data" / "classification"
ORIGINAL_CASES = CASES / "cases.csv"
REPLACEMENT_UID = "legacy:bed14_20260503_003426_cam0_rf_b1_p01.png"
MODELS = (("hard_ce", "Hard additional training"), ("soft_ce", "Soft additional training"))
FOLD_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#555555")
FOLD_STYLES = ("-", "--", "-.", ":", (0, (5, 2)))
MM = 1 / 25.4

import argparse
import hashlib
from io import BytesIO

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

FONT = "Arial" if any(f.name == "Arial" for f in font_manager.fontManager.ttflist) else "Liberation Sans"
plt.rcParams.update({
    "font.family": FONT, "font.size": 9, "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.linewidth": 0.8, "savefig.facecolor": "white",
})


def save_rasters(fig, output, name, width_pixels, height_pixels, dpi):
    # Render at the previous export scale so text and photo placement keep their proportions.
    base_dpi = width_pixels / fig.get_figwidth()
    fig.set_size_inches((width_pixels + 0.01) / base_dpi, (height_pixels + 0.01) / base_dpi)
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=base_dpi)
    plt.close(fig)
    stream.seek(0)
    with Image.open(stream) as rendered:
        if rendered.size != (width_pixels, height_pixels):
            raise ValueError(f"Unexpected raster size for {name}: {rendered.size}")
        rgb = rendered.convert("RGB")
        rgb.save(output / f"{name}.png", dpi=(dpi, dpi))
        rgb.save(output / f"{name}.tif", compression="tiff_lzw", dpi=(dpi, dpi))


def load_test_data():
    test = pd.read_csv(E07 / "test_predictions.csv").set_index("uid", verify_integrity=True)
    stored = pd.read_csv(E07 / "confusion_counts.csv")
    if len(test) != 668 or test.bed.nunique() != 19:
        raise ValueError("Expected the 668-image, 19-bed E07 held-out test")

    matrices = {}
    for model, _ in MODELS:
        probabilities = test[[f"{model}_p{i}" for i in range(5)]].to_numpy()
        if not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0):
            raise ValueError(f"Invalid probabilities for {model}")
        predicted = probabilities.argmax(axis=1)
        if not np.array_equal(predicted, test[f"{model}_pred_stage"]):
            raise ValueError(f"Predicted stage differs from argmax for {model}")
        matrix = np.zeros((5, 5), dtype=int)
        np.add.at(matrix, (test.stage.to_numpy(dtype=int), predicted), 1)
        reference = stored.loc[stored.model == model].pivot(index="actual_stage", columns="predicted_stage", values="count")
        if not np.array_equal(matrix, reference.to_numpy()):
            raise ValueError(f"Recalculated confusion matrix differs from E07 summary for {model}")
        matrices[model] = matrix
    return test, matrices


def figure_9(matrices, output):
    # Geometry and annotation rules from Figure_09.py.
    fig = plt.figure(figsize=(180 * MM, 87 * MM))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, .055], left=.083, right=.925,
                           bottom=.18, top=.91, wspace=.23)
    for panel, (model, label) in enumerate(MODELS):
        ax = fig.add_subplot(grid[0, panel])
        counts = matrices[model]
        percent = 100 * counts / counts.sum(axis=1, keepdims=True)
        image = ax.imshow(percent, cmap="Blues", vmin=0, vmax=100)
        for i, j in np.ndindex(counts.shape):
            n = counts[i, j]
            text = f"{n}\n{percent[i, j]:.1f}%" if n else "0"
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="white" if percent[i, j] >= 55 else "#17212b", linespacing=1.25)
        ax.set(xticks=range(5), yticks=range(5), xlabel="Predicted stage",
               ylabel="Human-assigned stage" if panel == 0 else "")
        ax.tick_params(length=0, pad=5)
        ax.spines[:].set_visible(False)
        ax.text(0, 1.055, f"({chr(97 + panel)})", transform=ax.transAxes, weight="bold", fontsize=11.5)
        ax.text(.5, 1.055, label, transform=ax.transAxes, ha="center", fontsize=10)
    color_bar = fig.colorbar(image, cax=fig.add_subplot(grid[0, 2]), ticks=[0, 25, 50, 75, 100])
    color_bar.set_label("Within-stage proportion (%)", fontsize=9)
    color_bar.outline.set_visible(False)
    save_rasters(fig, output, "Figure 9", 6268, 3030, 1000)


def axes_style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=.5)
    ax.set_axisbelow(True)
    ax.tick_params(width=.7, length=3)


def figure_s4(output):
    # Six-panel arrangement and fold colors from Figure_S02.py.
    endpoint = pd.read_csv(E07 / "fold_metrics.csv").set_index(["model", "fold"], verify_integrity=True)
    expected = pd.MultiIndex.from_product(([m for m, _ in MODELS], range(1, 6)), names=endpoint.index.names)
    if set(endpoint.index) != set(expected):
        raise ValueError("Expected a final-epoch validation record for both conditions in all five folds")

    fig, axes = plt.subplots(2, 3, figsize=(180 * MM, 135 * MM))
    fig.subplots_adjust(left=.11, right=.985, top=.94, bottom=.15, wspace=.47, hspace=.55)
    for row, (model, label) in enumerate(MODELS):
        train = axes[row, 0]
        for f, (color, style) in enumerate(zip(FOLD_COLORS, FOLD_STYLES), start=1):
            history = pd.read_csv(CASES / "history" / f"{label.split()[0].lower()}_fold_{f}.csv")
            if history.epoch.tolist() != list(range(1, 8)):
                raise ValueError(f"Invalid seven-epoch history for {model} fold {f}")
            train.plot(history.epoch, history.train_loss, color=color, linestyle=style, lw=1.1, label=f"Fold {f}")
        train.set(xlabel="Epoch", ylabel="Training loss", xlim=(.75, 7.25), xticks=[1, 3, 5, 7], ylim=(0, None))
        for col, (metric, ylabel, ticks) in enumerate((
            ("macro_f1", "Validation macro-F1", [.70, .74, .78, .82]),
            ("expected_stage_mae", "Validation expected-stage MAE", [.22, .24, .26, .28]),
        ), start=1):
            ax = axes[row, col]
            lo, hi = endpoint[metric].min(), endpoint[metric].max()
            pad = (hi - lo) * .10
            for f, color in enumerate(FOLD_COLORS, start=1):
                ax.plot(f, endpoint.loc[(model, f), metric], marker="o", ms=5, color=color)
            ax.set(xlabel="Fold", ylabel=ylabel, xlim=(.6, 5.4), xticks=range(1, 6),
                   yticks=ticks, ylim=(min(ticks[0], lo - pad), max(ticks[-1], hi + pad)))
        for col, ax in enumerate(axes[row]):
            axes_style(ax)
            pos = ax.get_position()
            fig.text(pos.x0 - .035, pos.y1 + .018, f"({chr(97 + row * 3 + col)})",
                     weight="bold", fontsize=11.5, ha="left", va="bottom")
        fig.text(.014, .745 if row == 0 else .34, label.split()[0], rotation=90,
                 ha="center", va="center", fontsize=10, weight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.54, .015), ncol=5, frameon=False)
    save_rasters(fig, output, "Figure S4", 5894, 4421, 1000)


def figure_s5(test, output):
    # Preserve the Figure_S03.py canvas and five of its six source crops.
    cases = pd.read_csv(ORIGINAL_CASES).set_index("Panel", verify_integrity=True)
    if cases.index.tolist() != list("abcdef"):
        raise ValueError("Unexpected original Fig. S3 panel list")
    cases.loc["c", "uid"] = REPLACEMENT_UID
    manifest = pd.read_csv(CASES / "manifest.csv").set_index("uid", verify_integrity=True)
    fig = plt.figure(figsize=(180 * MM, 155 * MM))
    expected = [(2, 4, 3), (1, 3, 3), (4, 3, 2), (4, 3, 3), (4, 3, 3), (3, 2, 2)]
    for n, (panel, original) in enumerate(cases.iterrows()):
        uid = original.uid
        row = test.loc[uid]
        source = manifest.loc[uid]
        observed = tuple(int(row[k]) for k in ("stage", "hard_ce_pred_stage", "soft_ce_pred_stage"))
        if observed != expected[n] or row.stage != source.stage or source.split != "locked_test":
            raise ValueError(f"Unexpected E07 panel selection or prediction for panel {panel}")
        path = CASES / source.path
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != source.sha256:
            raise ValueError(f"The native crop does not match the classification manifest: {path}")
        with Image.open(BytesIO(payload)) as native:
            photo = np.asarray(native.convert("RGB"))
        left = .037 + (n % 3) * .327
        bottom = .515 if n < 3 else .055
        ax = fig.add_axes([left, bottom + .11, .282, .335])
        ax.imshow(photo, interpolation="none", aspect="equal")
        ax.axis("off")
        fig.text(left, bottom + .462, f"({panel})", weight="bold", fontsize=11.5)
        target = ", ".join(f"{i}: {row[f'soft_{i}']:.1f}" for i in range(5) if row[f"soft_{i}"] > 0)
        y, hard, soft = observed
        fig.text(left, bottom + .105,
                 f"{row.camera.upper()} | Human primary: {y}\nHard: {hard} | Soft: {soft}\nHuman target {{{target}}}",
                 ha="left", va="top", fontsize=8.5, linespacing=1.4)
    save_rasters(fig, output, "Figure S5", 3050, 2626, 500)


def main(figure=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.out_dir
    output.mkdir(parents=True, exist_ok=True)
    targets = ("09", "S04", "S05") if figure is None else (figure,)
    stems = {"09": "Figure 9", "S04": "Figure S4", "S05": "Figure S5"}
    if any((output / f"{stems[target]}.{extension}").exists()
           for target in targets for extension in ("png", "tif")):
        raise FileExistsError("Choose a new output directory.")
    if "09" in targets or "S05" in targets:
        test, matrices = load_test_data()
        if "09" in targets:
            figure_9(matrices, output)
        if "S05" in targets:
            figure_s5(test, output)
    if "S04" in targets:
        figure_s4(output)
    print("Created " + ", ".join(stems[target] for target in targets))


if __name__ == "__main__":
    main()
