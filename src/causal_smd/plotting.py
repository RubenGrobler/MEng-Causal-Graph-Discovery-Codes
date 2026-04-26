"""Shared matplotlib styling and plot helpers for thesis figures."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def apply_thesis_style() -> None:
    """Common matplotlib settings for figures destined for the thesis."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "lines.linewidth": 1.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.bbox": "tight",
            "savefig.dpi": 200,
        }
    )


def save_figure(fig: plt.Figure, path: Path, *, formats: Iterable[str] = ("png", "svg")) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(path.with_suffix(f".{ext}"), format=ext)
    plt.close(fig)


def barplot_metric_per_algorithm(
    summary: pd.DataFrame, *, metric: str, title: str, ylabel: str | None = None
) -> plt.Figure:
    """One bar per algorithm with mean ± std error bars, expects MultiIndex columns."""
    apply_thesis_style()
    means = summary[(metric, "mean")] if (metric, "mean") in summary.columns else summary[f"{metric}_mean"]
    stds = summary[(metric, "std")] if (metric, "std") in summary.columns else summary[f"{metric}_std"]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(means))
    ax.bar(x, means.values, yerr=stds.fillna(0).values, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(means.index, rotation=45, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel or metric)
    fig.tight_layout()
    return fig


def scatter_metric_vs_metric(
    df: pd.DataFrame,
    *,
    x_metric: str,
    y_metric: str,
    title: str,
) -> plt.Figure:
    """Scatter of two columns from a per-case dataframe (one point per case-algo)."""
    apply_thesis_style()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(df[x_metric], df[y_metric], s=12, alpha=0.6)
    ax.set_xlabel(x_metric)
    ax.set_ylabel(y_metric)
    ax.set_title(title)
    fig.tight_layout()
    return fig
