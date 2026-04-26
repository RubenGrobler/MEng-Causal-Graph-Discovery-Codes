"""Unsupervised analysis (Methodology Section 3.2.3).

Treats every (algorithm, case, run) discovered graph as one observation,
pairs each observation's unsupervised metrics with its supervised F1, and
computes Spearman rank correlations between each unsupervised metric and F1
(undirected, vs GT). Also produces scatter plots.

Inputs:
- ``results/discovered_graphs/static/<rep>/`` per-run adjacency CSVs

Outputs:
- ``results/07_unsupervised/spearman.csv`` - Spearman rho + p-value per metric
- ``figures/07_unsupervised/{metric}_vs_f1.{png,svg}``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from causal_smd.algorithms import STATIC_ALGORITHMS
from causal_smd.config import load_config
from causal_smd.io_utils import FIGURES_ROOT, RESULTS_ROOT, discovered_dir, ensure_dir, ground_truth_dir
from causal_smd.metrics_supervised import compute_supervised_metrics
from causal_smd.metrics_unsupervised import compute_unsupervised_metrics
from causal_smd.pipeline import _load_ground_truth_for_stem, _load_adjacency
from causal_smd.plotting import apply_thesis_style, save_figure


def _per_run_observations(
    discovered_root: Path,
    *,
    gt_root: Path,
    re_root: Path | None,
    threshold: float,
    algorithms: list[str],
) -> pd.DataFrame:
    rows: list[dict] = []
    for case_dir in sorted(discovered_root.glob("*_adj_matrices")):
        stem = case_dir.name.replace("_adj_matrices", "")
        gt = _load_ground_truth_for_stem(stem, gt_root=gt_root)
        re = _load_ground_truth_for_stem(stem, gt_root=re_root) if re_root else None
        if gt is None:
            continue
        for algo in algorithms:
            for f in sorted(case_dir.glob(f"{algo}_*.csv")):
                adj = _load_adjacency(f)
                if adj.shape != gt.shape:
                    continue
                sup = compute_supervised_metrics(adj, gt, re, threshold=threshold)
                unsup = compute_unsupervised_metrics(adj, threshold=threshold)
                rows.append({"case": stem, "algorithm": algo, "run": f.stem, **sup, **unsup})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--representation", default="rms_kurt_sc")
    parser.add_argument("--algorithms", nargs="+", default=list(STATIC_ALGORITHMS))
    args = parser.parse_args()

    cfg = load_config(args.config)
    discovered_root = discovered_dir(regime="static", representation=args.representation)
    out_dir = ensure_dir(RESULTS_ROOT / "07_unsupervised")
    fig_dir = FIGURES_ROOT / "07_unsupervised"

    df = _per_run_observations(
        discovered_root,
        gt_root=ground_truth_dir("ground_truth"),
        re_root=ground_truth_dir("reasonable_edges"),
        threshold=cfg.binarisation_threshold,
        algorithms=args.algorithms,
    )
    if df.empty:
        print("No per-run observations available; run scripts/04_supervised.py first.")
        return
    df.to_csv(out_dir / "per_run_observations.csv", index=False)

    target = "F1_undirected"
    metrics = ["sparsity", "node_degree_entropy", "avg_path_length", "adjacency_rank"]
    rows: list[dict] = []
    apply_thesis_style()
    import matplotlib.pyplot as plt

    for metric in metrics:
        valid = df[[metric, target]].dropna()
        if valid.empty:
            continue
        rho, pval = spearmanr(valid[metric], valid[target])
        rows.append({"metric": metric, "spearman_rho": rho, "p_value": pval, "n": len(valid)})

        fig, ax = plt.subplots(figsize=(5, 4.5))
        ax.scatter(valid[metric], valid[target], s=8, alpha=0.4)
        ax.set_xlabel(metric)
        ax.set_ylabel("F1 (undirected, vs GT)")
        ax.set_title(f"{metric} vs F1 (rho={rho:.3f}, p={pval:.2e})")
        fig.tight_layout()
        save_figure(fig, fig_dir / f"{metric}_vs_f1")

    spearman = pd.DataFrame(rows)
    spearman.to_csv(out_dir / "spearman.csv", index=False)
    print(f"\nSpearman correlations (vs {target}):")
    print(spearman.to_string(index=False))
    print(f"\nFigures written to {fig_dir}/")


if __name__ == "__main__":
    main()
