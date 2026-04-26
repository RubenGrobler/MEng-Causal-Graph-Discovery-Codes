"""Hyperparameter sensitivity analysis (Methodology Section 3.3).

Reproduces ``tab:hyper_metrics`` (edge density across cases) and
``tab:hyper_f1`` (F1 across cases). Uses the three-case grid in
``configs/hyperparameter_sweeps.yaml`` and a single representative dataset
(default: the ``varying_m_varying_c_varying_k`` case in the chosen
representation).

Outputs:
- ``results/08_hyperparameter/edge_density_table.csv``
- ``results/08_hyperparameter/f1_table.csv``
- corresponding LaTeX tables under ``results/08_hyperparameter/*.tex``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from causal_smd.algorithms import (
    DYNAMIC_ALGORITHMS,
    STATIC_ALGORITHMS,
    run_algorithm,
)
from causal_smd.config import load_config, load_hyperparameter_sweeps
from causal_smd.ground_truth import (
    build_ground_truth,
    case_filename_stem,
)
from causal_smd.io_utils import (
    RESULTS_ROOT,
    dynamic_data_dir,
    ensure_dir,
    static_data_dir,
)
from causal_smd.metrics_supervised import compute_supervised_metrics


def _to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    out = "\\begin{table}[h!]\n\\centering\n"
    out += f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
    out += df.to_latex(float_format=lambda x: f"{x:.3f}")
    out += "\\end{table}\n"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--representation", default="rms_kurt_sc")
    parser.add_argument(
        "--case",
        default="varying_m_varying_c_varying_k",
        help="Suffix portion of the case stem (after samples=N_).",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    sweeps = load_hyperparameter_sweeps()

    n = cfg.n_default_samples
    static_csv = static_data_dir(args.representation) / f"samples={n}_{args.case}.csv"
    dyn_csv = dynamic_data_dir() / f"samples={n}_{args.case}.csv"
    if not static_csv.exists() or not dyn_csv.exists():
        raise FileNotFoundError(
            "Run scripts/01_generate_data.py first; missing\n"
            f"  {static_csv}\n  {dyn_csv}"
        )

    varied_set = set()
    for token in args.case.split("_"):
        if token.startswith("m"):
            varied_set.add("m")
        elif token == "c":
            varied_set.add("c")
        elif token == "k":
            varied_set.add("k")
        elif token == "x0":
            varied_set.add("x_0")
        elif token == "v0":
            varied_set.add("v_0")
    gt = build_ground_truth(varied_set)

    static_df = pd.read_csv(static_csv)
    dynamic_df = pd.read_csv(dyn_csv)

    edge_density = pd.DataFrame(index=sorted(sweeps.keys()), columns=["Case 1", "Case 2", "Case 3"], dtype=float)
    f1 = pd.DataFrame(index=sorted(sweeps.keys()), columns=["Case 1", "Case 2", "Case 3"], dtype=float)

    for algo, cases in sweeps.items():
        is_dyn = algo in DYNAMIC_ALGORITHMS
        data = dynamic_df if is_dyn else static_df
        for case_idx, params in enumerate(cases):
            case_label = f"Case {case_idx + 1}"
            try:
                adj, _ = run_algorithm(algo, data, params=params, seed=cfg.seed + 42 * (case_idx + 1))
            except Exception as exc:
                print(f"  [WARN] {algo} {case_label}: {exc}")
                continue
            nonzero = adj[adj > 0]
            edge_density.loc[algo, case_label] = float(np.mean(nonzero)) if nonzero.size else 0.0
            if adj.shape == gt.shape:
                m = compute_supervised_metrics(adj, gt, threshold=cfg.binarisation_threshold)
                f1.loc[algo, case_label] = m["F1"]

    out_dir = ensure_dir(RESULTS_ROOT / "08_hyperparameter")
    edge_density.to_csv(out_dir / "edge_density_table.csv")
    f1.to_csv(out_dir / "f1_table.csv")

    avg_density = edge_density.mean(axis=1).rename("Edge density")
    avg_density.to_csv(out_dir / "edge_density_average.csv", header=True)

    (out_dir / "edge_density_table.tex").write_text(
        _to_latex(
            avg_density.to_frame(),
            caption="Average edge density for varying hyperparameters.",
            label="tab:hyper_metrics",
        )
    )
    (out_dir / "f1_table.tex").write_text(
        _to_latex(f1, caption="Algorithm F1 score across three hyperparameter configurations.", label="tab:hyper_f1")
    )

    print(f"Edge density (avg across 3 cases):\n{avg_density.to_string()}\n")
    print(f"F1 per case:\n{f1.to_string()}\n")
    print(f"Wrote tables to {out_dir}/")


if __name__ == "__main__":
    main()
