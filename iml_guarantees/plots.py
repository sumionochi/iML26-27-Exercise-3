"""Plot helpers shared by the case scripts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"


def plot_importances(table: pd.DataFrame, title: str, filename: str, highlight=()) -> Path:
    """Grouped horizontal bar chart: one bar per (feature, method) with ±1 std error bars.

    table needs the columns feature, method, importance, std (what pfi/cfi/loco return, concatenated).
    highlight: feature names to print in bold, e.g. the ones the case is about.
    """
    methods = list(dict.fromkeys(table["method"]))
    features = list(dict.fromkeys(table["feature"]))
    height = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(features) + 1.5))
    for k, m in enumerate(methods):
        t = table[table["method"] == m].set_index("feature").reindex(features)
        ypos = np.arange(len(features)) + k * height
        ax.barh(ypos, t["importance"], height, xerr=t["std"], label=m, capsize=2)
    ax.set_yticks(np.arange(len(features)) + height * (len(methods) - 1) / 2, features)
    for label in ax.get_yticklabels():
        if label.get_text() in highlight:
            label.set_fontweight("bold")
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("importance = loss increase")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return _save(fig, filename)


def plot_permutation_scatter(x_a, x_b, x_a_new, name_a: str, name_b: str, title: str, filename: str) -> Path:
    """Two scatter plots side by side: the real (x_a, x_b) points and the points after changing x_a.

    Shows whether a permutation creates data points that never occur in reality (extrapolation).
    """
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharex=True, sharey=True)
    for ax, xa, sub in [(axes[0], x_a, "real data"), (axes[1], x_a_new, f"after changing {name_a}")]:
        ax.scatter(xa, x_b, s=8, alpha=0.5)
        ax.set_title(sub)
        ax.set_xlabel(name_a)
    axes[0].set_ylabel(name_b)
    fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, filename)


def _save(fig, filename: str) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
