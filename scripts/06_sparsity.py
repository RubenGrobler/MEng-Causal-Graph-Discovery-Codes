"""Sparsity analysis + dataset-composition study (Methodology Section 3.2.2).

For the chosen representation (default: ``rms_kurt_sc``):

1. Runs the discovered-graph pipeline for each n in {100, 200, 500, 1000, 2000}
   (subdirectories ``data/static/<rep>/sparsity_n=<N>/`` from script 01).
2. Aggregates F1 vs n curves per algorithm and plots them.
3. Repeats for the dynamic regime, including the dataset-composition
   variants (5x200, 10x100, 20x50).

Outputs ``figures/06_sparsity/{static,dynamic,composition}_*.png``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from causal_smd.algorithms import DYNAMIC_ALGORITHMS, STATIC_ALGORITHMS
from causal_smd.config import load_algorithms_config, load_config
from causal_smd.io_utils import FIGURES_ROOT, RESULTS_ROOT, ensure_dir, metrics_dir
from causal_smd.pipeline import run_study
from causal_smd.plotting import apply_thesis_style, save_figure


def _sweep_runs(*, regime: str, representation: str | None, variants: list[str], cfg, algorithms, n_runs: int) -> dict:
    """Run discovery + evaluation for each variant and collect summary tables."""
    results: dict = {}
    for variant in variants:
        run_study(
            regime=regime,
            representation=representation,
            variant=variant,
            algorithms=algorithms,
            n_runs=n_runs,
            base_seed=cfg.seed,
            threshold=cfg.binarisation_threshold,
        )
        agg = metrics_dir(regime=regime, representation=representation, variant=variant) / "summary_aggregated.csv"
        if agg.exists():
            results[variant] = pd.read_csv(agg, index_col=0)
    return results


def _plot_curve(results: dict[str, pd.DataFrame], *, variant_to_x, x_label: str, title: str, save_path: Path) -> None:
    apply_thesis_style()
    import matplotlib.pyplot as plt

    rows: list[dict] = []
    for variant, df in results.items():
        x = variant_to_x(variant)
        for algo, row in df.iterrows():
            rows.append({"variant": variant, "x": x, "algorithm": algo, "F1_undirected": row.get("F1_undirected_mean")})
    if not rows:
        return
    df = pd.DataFrame(rows)
    pivot = df.pivot_table(index="x", columns="algorithm", values="F1_undirected", aggfunc="mean").sort_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    for algo in pivot.columns:
        ax.plot(pivot.index, pivot[algo], marker="o", label=algo)
    ax.set_xlabel(x_label)
    ax.set_ylabel("F1 (undirected, vs GT)")
    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=7)
    fig.tight_layout()
    save_figure(fig, save_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--representation", default="rms_kurt_sc")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--include-dynamic", action="store_true",
                        help="Also run dynamic algorithms (slower).")
    args = parser.parse_args()
    cfg = load_config(args.config)
    algo_params = load_algorithms_config()
    n_runs = 3 if args.quick else cfg.runs_per_case

    sparsity_variants = [f"sparsity_n={n}" for n in cfg.sparsity_n_values]
    fig_dir = FIGURES_ROOT / "06_sparsity"
    out_dir = ensure_dir(RESULTS_ROOT / "06_sparsity")

    static_results = _sweep_runs(
        regime="static",
        representation=args.representation,
        variants=sparsity_variants,
        cfg=cfg,
        algorithms={a: algo_params["static"][a] for a in STATIC_ALGORITHMS},
        n_runs=n_runs,
    )
    _plot_curve(
        static_results,
        variant_to_x=lambda v: int(v.split("=")[-1]),
        x_label="n (samples)",
        title=f"Static F1 vs sparsity ({args.representation})",
        save_path=fig_dir / "static_f1_vs_n",
    )

    if args.include_dynamic:
        dyn_sparsity = _sweep_runs(
            regime="dynamic",
            representation=None,
            variants=sparsity_variants,
            cfg=cfg,
            algorithms={a: algo_params["dynamic"][a] for a in DYNAMIC_ALGORITHMS},
            n_runs=n_runs,
        )
        _plot_curve(
            dyn_sparsity,
            variant_to_x=lambda v: int(v.split("=")[-1]),
            x_label="n (samples)",
            title="Dynamic F1 vs sparsity",
            save_path=fig_dir / "dynamic_f1_vs_n",
        )

        composition_variants = [
            f"composition_{e.n_responses}x{e.samples_per_response}" for e in cfg.composition
        ]
        comp_results = _sweep_runs(
            regime="dynamic",
            representation=None,
            variants=composition_variants,
            cfg=cfg,
            algorithms={a: algo_params["dynamic"][a] for a in DYNAMIC_ALGORITHMS},
            n_runs=n_runs,
        )
        _plot_curve(
            comp_results,
            variant_to_x=lambda v: int(v.split("_")[-1].split("x")[0]),
            x_label="Number of responses",
            title="Dynamic F1 vs dataset composition",
            save_path=fig_dir / "dynamic_f1_vs_composition",
        )

    summary_rows: list[dict] = []
    for label, results in (("static", static_results),):
        for variant, df in results.items():
            for algo, row in df.iterrows():
                summary_rows.append(
                    {"regime": label, "variant": variant, "algorithm": algo,
                     "F1_undirected_mean": row.get("F1_undirected_mean"),
                     "F1_undirected_std": row.get("F1_undirected_std")}
                )
    pd.DataFrame(summary_rows).to_csv(out_dir / "sparsity_summary.csv", index=False)
    print(f"Wrote {out_dir}/sparsity_summary.csv and figures to {fig_dir}/")


if __name__ == "__main__":
    main()
