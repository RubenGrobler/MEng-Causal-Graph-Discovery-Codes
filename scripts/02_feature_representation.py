"""Compare static causal-discovery performance across the three time-series
feature representations (Methodology Step 1).

Runs every static algorithm on the three static datasets produced by
``01_generate_data.py`` (envelope, rms_kurt, rms_kurt_sc), then reports the
mean F1 (undirected, vs ground truth) for each representation. The
representation with the highest mean F1 is selected for downstream studies.

Outputs:

- ``results/discovered_graphs/static/<rep>/`` per-run adjacency CSVs
- ``results/metrics/static/<rep>/`` per-case metrics + summary
- ``results/feature_representation_summary.csv`` : avg F1 per (rep, algo)
- ``figures/02_feature_representation/avg_f1.png/svg`` : grouped bar plot
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from causal_smd.algorithms import STATIC_ALGORITHMS
from causal_smd.config import load_algorithms_config, load_config
from causal_smd.features import REPRESENTATIONS
from causal_smd.io_utils import (
    FIGURES_ROOT,
    RESULTS_ROOT,
    ensure_dir,
    metrics_dir,
)
from causal_smd.pipeline import run_study
from causal_smd.plotting import apply_thesis_style, save_figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--quick", action="store_true",
                        help="Use only 3 runs/case instead of the configured runs_per_case.")
    parser.add_argument("--algorithms", nargs="+", default=list(STATIC_ALGORITHMS),
                        choices=list(STATIC_ALGORITHMS))
    args = parser.parse_args()

    cfg = load_config(args.config)
    algo_params = load_algorithms_config()["static"]
    selected = {a: algo_params.get(a, {}) for a in args.algorithms}
    n_runs = 3 if args.quick else cfg.runs_per_case

    summary_rows: list[dict] = []
    for rep in REPRESENTATIONS:
        print(f"\n=== Representation: {rep} ===")
        run_study(
            regime="static",
            representation=rep,
            variant=None,
            algorithms=selected,
            n_runs=n_runs,
            base_seed=cfg.seed,
            threshold=cfg.binarisation_threshold,
        )

        agg_path = metrics_dir(regime="static", representation=rep) / "summary_aggregated.csv"
        if not agg_path.exists():
            print(f"  [WARN] missing {agg_path}")
            continue
        agg = pd.read_csv(agg_path, index_col=0)
        for algo, row in agg.iterrows():
            summary_rows.append(
                {
                    "representation": rep,
                    "algorithm": algo,
                    "F1_undirected_mean": row.get("F1_undirected_mean"),
                    "F1_undirected_std": row.get("F1_undirected_std"),
                    "F1_mean": row.get("F1_mean"),
                    "F1_std": row.get("F1_std"),
                }
            )

    summary = pd.DataFrame(summary_rows)
    summary_path = RESULTS_ROOT / "feature_representation_summary.csv"
    ensure_dir(summary_path.parent)
    summary.to_csv(summary_path, index=False)
    print(f"\nWrote {summary_path}")

    if summary.empty:
        print("No metrics produced; skipping figure.")
        return

    pivot = summary.pivot(index="algorithm", columns="representation", values="F1_undirected_mean")
    apply_thesis_style()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("F1 (undirected, vs GT)")
    ax.set_title("Static causal-discovery F1 across feature representations")
    ax.set_xlabel("")
    fig.tight_layout()
    save_figure(fig, FIGURES_ROOT / "02_feature_representation" / "avg_f1")

    rep_means = summary.groupby("representation")["F1_undirected_mean"].mean().sort_values(ascending=False)
    print("\nMean F1 per representation:")
    print(rep_means.to_string())
    print(f"\n=> Best representation: {rep_means.idxmax()}")


if __name__ == "__main__":
    main()
