"""Supervised analysis: edge detection + edge orientation (Methodology Step 3).

Runs (or re-uses cached results from) the chosen representation across all
31 cases x ``runs_per_case`` runs, and produces:

- Per-case metric tables under ``results/metrics/static/<rep>/``
- ``figures/04_supervised/edge_detection_f1.{png,svg}`` - bar plot of mean
  F1 (undirected, vs GT)
- ``figures/04_supervised/edge_orientation.{png,svg}`` - mean orientation
  accuracy (correctly directed / total detected)

Both static and (with ``--include-dynamic``) dynamic algorithms are reported.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from causal_smd.algorithms import DYNAMIC_ALGORITHMS, STATIC_ALGORITHMS
from causal_smd.config import load_algorithms_config, load_config
from causal_smd.io_utils import FIGURES_ROOT, metrics_dir
from causal_smd.pipeline import run_study
from causal_smd.plotting import apply_thesis_style, save_figure


def _maybe_run(
    *, regime: str, representation: str | None, algorithms: dict, n_runs: int, cfg
) -> None:
    run_study(
        regime=regime,
        representation=representation,
        variant=None,
        algorithms=algorithms,
        n_runs=n_runs,
        base_seed=cfg.seed,
        threshold=cfg.binarisation_threshold,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--representation", default="rms_kurt_sc")
    parser.add_argument("--quick", action="store_true",
                        help="Use 3 runs/case instead of the configured runs_per_case.")
    parser.add_argument("--include-dynamic", action="store_true")
    parser.add_argument("--algorithms", nargs="+", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    algo_params = load_algorithms_config()
    n_runs = 3 if args.quick else cfg.runs_per_case

    if args.algorithms is None:
        static_set = list(STATIC_ALGORITHMS)
        dynamic_set = list(DYNAMIC_ALGORITHMS) if args.include_dynamic else []
    else:
        static_set = [a for a in args.algorithms if a in STATIC_ALGORITHMS]
        dynamic_set = [a for a in args.algorithms if a in DYNAMIC_ALGORITHMS]

    if static_set:
        _maybe_run(
            regime="static",
            representation=args.representation,
            algorithms={a: algo_params["static"][a] for a in static_set},
            n_runs=n_runs,
            cfg=cfg,
        )
    if dynamic_set:
        _maybe_run(
            regime="dynamic",
            representation=None,
            algorithms={a: algo_params["dynamic"][a] for a in dynamic_set},
            n_runs=n_runs,
            cfg=cfg,
        )

    static_summary_path = metrics_dir(regime="static", representation=args.representation) / "summary_aggregated.csv"
    summaries: list[pd.DataFrame] = []
    if static_summary_path.exists():
        df = pd.read_csv(static_summary_path, index_col=0)
        df["regime"] = "static"
        summaries.append(df)
    if dynamic_set:
        dyn_summary_path = metrics_dir(regime="dynamic") / "summary_aggregated.csv"
        if dyn_summary_path.exists():
            df = pd.read_csv(dyn_summary_path, index_col=0)
            df["regime"] = "dynamic"
            summaries.append(df)
    if not summaries:
        print("No summaries found; nothing to plot.")
        return

    summary = pd.concat(summaries)
    apply_thesis_style()
    import matplotlib.pyplot as plt

    out = FIGURES_ROOT / "04_supervised"

    f1u = summary["F1_undirected_mean"].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    f1u.plot(kind="bar", ax=ax, color="#2563eb")
    ax.set_ylabel("F1 (undirected, vs GT)")
    ax.set_title(f"Edge detection - {args.representation}")
    ax.set_xlabel("")
    fig.tight_layout()
    save_figure(fig, out / "edge_detection_f1")

    if "orientation_accuracy_mean" in summary.columns:
        orient = summary["orientation_accuracy_mean"].sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(8, 4))
        orient.plot(kind="bar", ax=ax, color="#16a34a")
        ax.set_ylabel("Orientation accuracy")
        ax.set_title(f"Edge orientation - {args.representation}")
        ax.set_xlabel("")
        fig.tight_layout()
        save_figure(fig, out / "edge_orientation")

    print(f"\nFigures written to {out}/")


if __name__ == "__main__":
    main()
