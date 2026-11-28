"""Plotting routines retained from the previous figure drivers."""


import math
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import numpy as np


MODELS = [
    ("Baseline CNN", "A_step", "cnn_only", "#62676D", "o"),
    ("Direct", "454columns", "direct", "#0072B2", "s"),
    ("Residual", "454columns", "residual", "#009E73", "^"),
    ("50:50 blend", "454columns", "blend50", "#D55E00", "D"),
]


def set_style():
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "axes.spines.top": False, "axes.spines.right": False,
        "text.color": "#222222", "axes.labelcolor": "#222222",
        "xtick.color": "#333333", "ytick.color": "#333333",
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def stage_figure(long, stage_metrics, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.9))
    counts = stage_metrics.loc[stage_metrics.Model.eq("Baseline CNN"), "n"].to_numpy()
    x = np.arange(5)
    width = 0.185
    handles = []
    for i, (label, _, _, color, _) in enumerate(MODELS):
        positions = x + (i - 1.5) * width
        sm = stage_metrics.loc[stage_metrics.Model.eq(label)].sort_values("cnn_pred_stage")
        axes[0].bar(positions, sm.rmse, width=width * 0.92, color=color,
                    edgecolor="white", linewidth=0.3, zorder=3)
        errors = [long.loc[long.Model.eq(label) & long.cnn_pred_stage.eq(s), "error_g"].to_numpy()
                  for s in range(5)]
        axes[1].boxplot(errors, positions=positions, widths=width * 0.82, patch_artist=True,
                        manage_ticks=False, whis=1.5, showfliers=True,
                        boxprops=dict(facecolor=color, edgecolor=color, alpha=0.7, linewidth=0.65),
                        medianprops=dict(color="#111111", linewidth=0.9),
                        whiskerprops=dict(color=color, linewidth=0.7),
                        capprops=dict(color=color, linewidth=0.7),
                        flierprops=dict(marker="o", markersize=2.1, markerfacecolor="none",
                                        markeredgecolor=color, markeredgewidth=0.65))
        handles.append(Patch(facecolor=color, label=label))
    for i, ax in enumerate(axes):
        ax.set_xticks(x, [f"{s}\n(n = {n})" for s, n in enumerate(counts)])
        ax.set_xlim(-0.65, 4.65)
        ax.set_xlabel("CNN-predicted stage", labelpad=7)
        ax.text(-0.15, 1.025, f"({chr(97+i)})", transform=ax.transAxes, weight="bold", fontsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E7E7E7", linewidth=0.5)
        ax.tick_params(axis="x", length=0, pad=5)
    axes[0].set_ylabel("RMSE (g)")
    axes[0].set_ylim(0, math.ceil(stage_metrics.rmse.max() / 5) * 5 + 1)
    axes[0].yaxis.set_major_locator(MultipleLocator(5))
    axes[1].set_ylabel("Prediction error (g)")
    extent = math.ceil(float(long.error_g.abs().max()) / 25) * 25
    axes[1].set_ylim(-extent - 4, extent + 4)
    axes[1].yaxis.set_major_locator(MultipleLocator(50 if extent > 100 else 25))
    axes[1].axhline(0, color="#333333", lw=0.9, ls=(0, (4, 3)), zorder=1)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.99),
               ncol=4, frameon=False, handlelength=1.5, columnspacing=2.2)
    fig.subplots_adjust(left=0.082, right=0.99, bottom=0.235, top=0.85, wspace=0.30)
    fig.savefig(path, dpi=600, facecolor="white")
    plt.close(fig)


def scatter_figure(long, path):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.5), sharex=True, sharey=True)
    extrema = long[["y_true", "prediction"]].to_numpy()
    low = math.floor(min(0.0, float(extrema.min())) / 25) * 25
    high = math.ceil(float(extrema.max()) / 25) * 25
    if high == extrema.max():
        high += 25
    for i, (ax, (label, _, _, color, marker)) in enumerate(zip(axes.flat, MODELS)):
        part = long.loc[long.Model.eq(label)]
        ax.plot([low, high], [low, high], color="#525252", lw=0.85, ls=(0, (4, 3)), zorder=1)
        ax.scatter(part.y_true, part.prediction, s=14, color=color, alpha=0.56,
                   edgecolors="none", marker=marker, zorder=2)
        ax.set(xlim=(low, high), ylim=(low, high), aspect="equal")
        ax.xaxis.set_major_locator(MultipleLocator(50))
        ax.yaxis.set_major_locator(MultipleLocator(50))
        ax.text(0.045, 0.95, f"({chr(97+i)})  {label}", transform=ax.transAxes,
                ha="left", va="top", fontsize=10, weight="bold")
        ax.tick_params(direction="out", length=3, labelbottom=True, labelleft=True)
    fig.supxlabel("Observed fresh weight (g)", y=0.028, fontsize=10)
    fig.supylabel("Predicted fresh weight (g)", x=0.025, fontsize=10)
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.105, top=0.98, wspace=0.17, hspace=0.18)
    fig.savefig(path, dpi=600, facecolor="white")
    plt.close(fig)
