"""Figures for the README. They show aggregate results only."""

import os

from src.common import PROJECT_DIR

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".tmp" / "matplotlib"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

# Colour-blind-safe colours, one fixed colour per model.
MODELS = {
    "catboost_with_acuity": ("CatBoost, all features", "#257de0", "o"),
    "logistic_with_acuity": ("Logistic, all features", "#f47230", "s"),
    "acuity_alone": ("Acuity alone", "#00b894", "^"),
}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def new_figure(title, xlabel, ylabel, size=(6.4, 4.8)):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    return fig, ax


def save(fig, ax, path, legend=True):
    if legend:
        ax.legend(frameon=False, labelcolor=INK)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def roc(truth, risks, aurocs, path):
    fig, ax = new_figure("ROC curve: telling ICU patients from the others",
                         "False positive rate (share of non-ICU visits flagged)",
                         "True positive rate (share of ICU patients found)", size=(5.8, 5.6))
    for name, (label, color, _) in MODELS.items():
        false_positive, true_positive, _ = roc_curve(truth, risks[name])
        # Acuity has only a few possible cutoffs, so show them as points.
        few = {"marker": "^", "markersize": 8} if len(false_positive) <= 10 else {}
        ax.plot(false_positive, true_positive, color=color, linewidth=2,
                label=f"{label} (AUROC {aurocs[name]:.3f})", **few)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", label="Random (AUROC 0.500)")
    ax.set(xlim=(0, 1), ylim=(0, 1.01), aspect="equal")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, ax, path)


def precision_recall(truth, risks, path):
    fig, ax = new_figure("Finding ICU patients vs avoiding false alarms",
                         "Recall (share of ICU patients found)", "Precision (share of flags that are right)")
    for name, (label, color, _) in MODELS.items():
        precision, recall, _ = precision_recall_curve(truth, risks[name])
        # The last point is a convention, not a real cutoff. Very small groups
        # of flagged visits are left out because they are unstable.
        shown = recall >= 0.02
        # Acuity has only a few possible cutoffs, so show them as points.
        few = {"marker": "^", "markersize": 8, "linestyle": ":"} if shown.sum() <= 10 else {}
        ax.plot(recall[shown], precision[shown], color=color, linewidth=2, label=label, **few)
    rate = np.mean(truth)
    ax.axhline(rate, color=MUTED, linewidth=1, linestyle="--", label=f"Random ({rate:.1%})")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, ax, path)


def calibration(tables, path):
    fig, ax = new_figure("Do predicted risks match reality?",
                         "Average predicted risk (log scale)", "Observed ICU rate (log scale)")
    values = [v for t in tables.values() for c in ("predicted", "observed") for v in t[c] if v > 0]
    low, high = min(values) / 1.5, min(1, max(values) * 1.5)
    ax.plot([low, high], [low, high], color=MUTED, linewidth=1, linestyle="--", label="Perfect")
    for name, (label, color, marker) in MODELS.items():
        table = tables[name][tables[name]["observed"] > 0]
        ax.plot(table["predicted"], table["observed"], color=color, linewidth=2, marker=marker,
                markersize=8, markeredgecolor="white", label=label)
    ax.set(xscale="log", yscale="log", xlim=(low, high), ylim=(low, high))
    for axis in (ax.xaxis, ax.yaxis):
        # Shows 0.1% as "0.1%"; the standard formatter rounds it to "0%".
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    save(fig, ax, path)


def caught(scores, path):
    fig, ax = new_figure("ICU patients found when flagging the riskiest visits",
                         "Share of all visits flagged", "Share of ICU patients found")
    shares = np.linspace(0, 0.5, 201)
    for name, (label, color, _) in MODELS.items():
        ax.plot(shares, scores[name].caught(shares), color=color, linewidth=2, label=label)
    ax.plot(shares, shares, color=MUTED, linewidth=1, linestyle="--", label="Random")
    ax.set(xlim=(0, 0.5), ylim=(0, 1))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, ax, path)


def importance(table, path):
    table = table.sort_values("auprc_drop")
    fig, ax = new_figure("What CatBoost relies on most", "Drop in AUPRC when the feature is shuffled",
                         "", size=(6.4, 5.2))
    bars = ax.barh(table["feature"], table["auprc_drop"], color="#257de0", height=0.62)
    ax.bar_label(bars, fmt="%.3f", padding=4, color=INK, fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.margins(x=0.12)
    save(fig, ax, path, legend=False)
