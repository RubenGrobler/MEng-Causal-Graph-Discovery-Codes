"""Algorithm robustness analysis (Methodology Step 2).

For each algorithm and each case, compute the per-edge agreement rate across
the ``runs_per_case`` repeated runs. The thesis defines an algorithm's "edge
density (certainty)" as the average value of nonzero entries in the
*averaged* adjacency matrix (i.e. how often the same edge appears across
seeds, conditional on it being detected at least once).

Algorithms whose edge density falls below the configured pruning threshold
are dropped from downstream supervised analysis. The retained algorithm list
is written to ``results/03_robustness/retained_algorithms.txt``.

Inputs (must already exist):

- ``results/discovered_graphs/static/<best_rep>/`` adjacency CSVs from script 02

The "best" representation defaults to ``rms_kurt_sc`` (Methodology winner)
but can be overridden via ``--representation``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from causal_smd.algorithms import DYNAMIC_ALGORITHMS, STATIC_ALGORITHMS
from causal_smd.config import load_config
from causal_smd.io_utils import (
    RESULTS_ROOT,
    discovered_dir,
    ensure_dir,
    FIGURES_ROOT,
)


def _edge_density_across_runs(case_dir: Path, algorithm: str) -> float | None:
    files = sorted(case_dir.glob(f"{algorithm}_*.csv"))
    if not files:
        return None
    matrices = [pd.read_csv(f, index_col=0).to_numpy().astype(float) for f in files]
    avg = np.mean(matrices, axis=0)
    nonzero = avg[avg > 0]
    if nonzero.size == 0:
        return 0.0
    return float(np.mean(nonzero))


def _collect(discovered_root: Path, algorithms: list[str]) -> pd.DataFrame:
    rows: list[dict] = []
    for case_dir in sorted(discovered_root.glob("*_adj_matrices")):
        for algo in algorithms:
            density = _edge_density_across_runs(case_dir, algo)
            if density is None:
                continue
            rows.append({"case": case_dir.name, "algorithm": algo, "edge_density": density})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--representation", default="rms_kurt_sc")
    parser.add_argument(
        "--include-dynamic",
        action="store_true",
        help="Also evaluate dynamic algorithms (must have run discovery first).",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)

    out_dir = ensure_dir(RESULTS_ROOT / "03_robustness")

    static_root = discovered_dir(regime="static", representation=args.representation)
    static_df = _collect(static_root, list(STATIC_ALGORITHMS))
    static_df.to_csv(out_dir / "static_per_case.csv", index=False)

    if args.include_dynamic:
        dyn_root = discovered_dir(regime="dynamic")
        dyn_df = _collect(dyn_root, list(DYNAMIC_ALGORITHMS))
        dyn_df.to_csv(out_dir / "dynamic_per_case.csv", index=False)
        all_df = pd.concat([static_df, dyn_df], ignore_index=True)
    else:
        all_df = static_df

    if all_df.empty:
        print("No discovered graphs found; run scripts/02_feature_representation.py first.")
        return

    avg = all_df.groupby("algorithm")["edge_density"].mean().sort_values(ascending=False)
    avg.to_csv(out_dir / "edge_density_per_algorithm.csv", header=["edge_density"])

    threshold = cfg.edge_density_pruning_threshold
    retained = avg[avg >= threshold].index.tolist()
    pruned = avg[avg < threshold].index.tolist()

    (out_dir / "retained_algorithms.txt").write_text("\n".join(retained) + "\n")
    (out_dir / "pruned_algorithms.txt").write_text("\n".join(pruned) + "\n")
    print(f"\nEdge density per algorithm:\n{avg.to_string()}\n")
    print(f"Retained (>= {threshold}): {retained}")
    print(f"Pruned   (< {threshold}): {pruned}")

    try:
        import matplotlib.pyplot as plt

        from causal_smd.plotting import apply_thesis_style, save_figure
        apply_thesis_style()
        fig, ax = plt.subplots(figsize=(7, 4))
        avg.plot(kind="bar", ax=ax, color=["#3b82f6" if a in retained else "#9ca3af" for a in avg.index])
        ax.axhline(threshold, linestyle="--", color="red", linewidth=1)
        ax.set_ylabel("Edge density (certainty)")
        ax.set_title("Algorithm robustness")
        ax.set_xlabel("")
        fig.tight_layout()
        save_figure(fig, FIGURES_ROOT / "03_robustness" / "edge_density")
    except Exception as exc:  # pragma: no cover
        print(f"[plot warning] {exc}")


if __name__ == "__main__":
    main()
