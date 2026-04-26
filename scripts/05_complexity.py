"""Complexity analysis (Methodology Section 3.2.1).

Aggregates the per-case metrics from script 04 into the
``tab:combined_frameworks`` and ``tab:unified`` groupings:

- single varying parameter (5 cases)
- two varying parameters (10 cases)
- three varying parameters (10 cases)
- four varying parameters (5 cases)
- five varying parameters (1 case)

Plots mean F1 and SHD vs the number of varying parameters per algorithm.

Re-uses ``results/metrics/static/<rep>/summary_per_case.csv`` and
``results/metrics/dynamic/summary_per_case.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from causal_smd.config import load_config
from causal_smd.io_utils import FIGURES_ROOT, RESULTS_ROOT, ensure_dir, metrics_dir
from causal_smd.plotting import apply_thesis_style, save_figure


VARIABLES = ("m", "c", "k", "x_0", "v_0")


def _count_varying(case_stem: str) -> int:
    keys = ("varying_m", "varying_c", "varying_k", "varying_x0", "varying_v0")
    return sum(1 for k in keys if k in case_stem)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--representation", default="rms_kurt_sc")
    parser.add_argument("--include-dynamic", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)

    paths = [metrics_dir(regime="static", representation=args.representation) / "summary_per_case.csv"]
    if args.include_dynamic:
        paths.append(metrics_dir(regime="dynamic") / "summary_per_case.csv")

    frames: list[pd.DataFrame] = []
    for p in paths:
        if not p.exists():
            print(f"[skip] {p} (run scripts/04_supervised.py first)")
            continue
        df = pd.read_csv(p, index_col=0)
        if "case" not in df.columns:
            continue
        frames.append(df)
    if not frames:
        print("No metrics found.")
        return

    df = pd.concat(frames)
    df["n_varying"] = df["case"].apply(_count_varying)

    out_dir = ensure_dir(RESULTS_ROOT / "05_complexity")
    df.to_csv(out_dir / "per_case_with_complexity.csv")

    grouped = df.groupby([df.index, "n_varying"]).mean(numeric_only=True)
    grouped.to_csv(out_dir / "mean_metrics_by_complexity.csv")

    apply_thesis_style()
    import matplotlib.pyplot as plt

    fig_dir = FIGURES_ROOT / "05_complexity"
    for metric, ylabel in (("F1_undirected", "F1 (undirected)"), ("SHD_undirected", "SHD (norm., undirected)")):
        col = f"{metric}"
        if col not in df.columns:
            continue
        pivot = df.pivot_table(index="n_varying", columns=df.index, values=col, aggfunc="mean")
        fig, ax = plt.subplots(figsize=(8, 4))
        for algo in pivot.columns:
            ax.plot(pivot.index, pivot[algo], marker="o", label=algo)
        ax.set_xlabel("Number of varying parameters")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Complexity scaling - {metric}")
        ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=7)
        fig.tight_layout()
        save_figure(fig, fig_dir / metric.lower())

    print(f"Wrote complexity outputs to {out_dir}/ and figures to {fig_dir}/")


if __name__ == "__main__":
    main()
