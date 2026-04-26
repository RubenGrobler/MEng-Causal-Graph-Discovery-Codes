"""Per-case orchestration: run a list of algorithms on a list of CSV cases,
write per-run adjacency CSVs and per-case metric tables.

Concept:

- ``run_discovery_for_case`` runs N seeded copies of each algorithm on one
  case CSV, writes ``{algorithm}_{run}.csv`` (square adjacency matrix) under
  ``results/discovered_graphs/<study>/<case_stem>_adj_matrices/``.

- ``evaluate_case`` reads those adjacency CSVs back, looks up the matching
  ground-truth and reasonable-edges CSV by case stem, and produces
  ``results/metrics/<study>/<case_stem>_metrics.csv`` with one row per
  algorithm, columns = supervised + unsupervised metrics.

The main entry point ``run_study`` chains both phases for a given study and
representation, with optional ``algorithms`` filter.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from causal_smd.algorithms import (
    DYNAMIC_ALGORITHMS,
    STATIC_ALGORITHMS,
    run_algorithm,
)
from causal_smd.ground_truth import (
    all_varying_subsets,
    case_filename_stem,
    case_label,
)
from causal_smd.io_utils import (
    discovered_dir,
    ensure_dir,
    ground_truth_dir,
    metrics_dir,
    static_data_dir,
    dynamic_data_dir,
)
from causal_smd.metrics_supervised import (
    compute_supervised_metrics,
    edge_orientation_breakdown,
)
from causal_smd.metrics_unsupervised import compute_unsupervised_metrics


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def run_discovery_for_case(
    case_csv: Path,
    *,
    algorithms: dict[str, dict],
    output_dir: Path,
    n_runs: int,
    base_seed: int,
    skip_existing: bool = True,
) -> None:
    """Run each ``algorithms`` entry ``n_runs`` times against the case CSV.

    Each run writes a square adjacency CSV at
    ``output_dir/{case_csv.stem}_adj_matrices/{algorithm}_{run}.csv``.
    """
    data = pd.read_csv(case_csv)
    case_out = ensure_dir(output_dir / f"{case_csv.stem}_adj_matrices")

    for algo_name, params in algorithms.items():
        for run in range(1, n_runs + 1):
            target = case_out / f"{algo_name}_{run}.csv"
            if skip_existing and target.exists():
                continue
            seed = base_seed + 42 * run
            try:
                adj, nodes = run_algorithm(algo_name, data, params=params, seed=seed)
            except Exception as exc:  # pragma: no cover - logged for the user
                print(f"  [WARN] {algo_name} run {run} on {case_csv.name}: {exc}")
                continue
            pd.DataFrame(adj, index=nodes, columns=nodes).to_csv(target)


def run_discovery_for_study(
    case_dir: Path,
    *,
    algorithms: dict[str, dict],
    output_dir: Path,
    n_runs: int,
    base_seed: int,
    skip_existing: bool = True,
) -> None:
    """Run discovery on every CSV in *case_dir*."""
    ensure_dir(output_dir)
    csvs = sorted(case_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No case CSVs found in {case_dir}")
    for csv in csvs:
        print(f"[discovery] {csv.name}")
        run_discovery_for_case(
            csv,
            algorithms=algorithms,
            output_dir=output_dir,
            n_runs=n_runs,
            base_seed=base_seed,
            skip_existing=skip_existing,
        )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _load_adjacency(path: Path) -> np.ndarray:
    df = pd.read_csv(path, index_col=0)
    return df.to_numpy().astype(float)


def _load_ground_truth_for_stem(stem: str, *, gt_root: Path) -> np.ndarray | None:
    """Load the GT for a case-stem CSV by matching on the varied parameter set."""
    varied = _varied_from_stem(stem)
    case_dir_name = f"{case_filename_stem(varied, 0)}_adj_matrices".replace(
        "samples=0", _samples_from_stem(stem)
    )
    p = gt_root / case_dir_name / "GROUND_TRUTH.csv"
    if not p.exists():
        # fall back to any directory in gt_root whose name encodes the same varied set
        for candidate in gt_root.iterdir():
            if not candidate.is_dir():
                continue
            cand_varied = _varied_from_stem(candidate.name.replace("_adj_matrices", ""))
            if cand_varied == varied:
                p = candidate / "GROUND_TRUTH.csv"
                break
    if not p.exists():
        return None
    return np.loadtxt(p, delimiter=",").astype(float)


def _varied_from_stem(stem: str) -> frozenset[str]:
    """Extract the varied-parameter set from a case stem like ``samples=1000_varying_m_varying_x0``."""
    out: set[str] = set()
    if "varying_m" in stem:
        out.add("m")
    if "varying_c" in stem:
        out.add("c")
    if "varying_k" in stem:
        out.add("k")
    if "varying_x0" in stem:
        out.add("x_0")
    if "varying_v0" in stem:
        out.add("v_0")
    return frozenset(out)


def _samples_from_stem(stem: str) -> str:
    for piece in stem.split("_"):
        if piece.startswith("samples="):
            return piece
    return "samples=?"


def _average_runs(case_adj_dir: Path, algorithm: str) -> np.ndarray | None:
    """Average all per-run adjacency CSVs for an algorithm in a case dir."""
    pattern = f"{algorithm}_*.csv"
    files = sorted(case_adj_dir.glob(pattern))
    if not files:
        return None
    matrices = [_load_adjacency(f) for f in files]
    return np.mean(matrices, axis=0)


def evaluate_case(
    case_adj_dir: Path,
    *,
    gt_root: Path,
    re_root: Path | None,
    algorithms: Iterable[str],
    threshold: float,
) -> pd.DataFrame:
    """Compute supervised + unsupervised metrics for one case directory.

    Returns a DataFrame indexed by algorithm name, with the union of
    supervised and unsupervised metric columns.
    """
    stem = case_adj_dir.name.replace("_adj_matrices", "")
    gt = _load_ground_truth_for_stem(stem, gt_root=gt_root)
    re = _load_ground_truth_for_stem(stem, gt_root=re_root) if re_root else None

    rows: list[dict] = []
    for algo in algorithms:
        avg = _average_runs(case_adj_dir, algo)
        if avg is None:
            continue
        row: dict = {"algorithm": algo}
        if gt is not None and avg.shape == gt.shape:
            row.update(compute_supervised_metrics(avg, gt, re, threshold=threshold))
            row.update(edge_orientation_breakdown(avg, gt, threshold=threshold))
        else:
            if gt is not None:
                row["_shape_mismatch"] = True
        row.update(compute_unsupervised_metrics(avg, threshold=threshold))
        rows.append(row)

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).set_index("algorithm")
    return df


def evaluate_study(
    discovered_root: Path,
    *,
    metrics_root: Path,
    gt_root: Path,
    re_root: Path | None,
    algorithms: Iterable[str],
    threshold: float,
) -> pd.DataFrame:
    """Run ``evaluate_case`` on every ``*_adj_matrices`` dir under
    *discovered_root*, write each per-case metrics CSV and a combined summary."""
    ensure_dir(metrics_root)
    summary_rows: list[pd.DataFrame] = []

    for case_dir in sorted(discovered_root.glob("*_adj_matrices")):
        df = evaluate_case(
            case_dir,
            gt_root=gt_root,
            re_root=re_root,
            algorithms=algorithms,
            threshold=threshold,
        )
        if df.empty:
            continue
        stem = case_dir.name.replace("_adj_matrices", "")
        df.to_csv(metrics_root / f"{stem}_metrics.csv")
        per_case = df.copy()
        per_case["case"] = stem
        summary_rows.append(per_case)

    if not summary_rows:
        return pd.DataFrame()
    summary = pd.concat(summary_rows)
    summary.to_csv(metrics_root / "summary_per_case.csv")
    grouped = summary.drop(columns=["case"]).groupby(level=0).agg(["mean", "std"])
    grouped.columns = [f"{m}_{stat}" for m, stat in grouped.columns]
    grouped.to_csv(metrics_root / "summary_aggregated.csv")
    return summary


# ---------------------------------------------------------------------------
# Convenience entrypoint - chain discovery + evaluation
# ---------------------------------------------------------------------------


def run_study(
    *,
    regime: str,
    representation: str | None,
    variant: str | None,
    algorithms: dict[str, dict],
    n_runs: int,
    base_seed: int,
    threshold: float,
    skip_existing: bool = True,
) -> Path:
    """Chain discovery + evaluation; return the metrics directory."""
    if regime == "static":
        if representation is None:
            raise ValueError("static regime requires a representation")
        case_dir = static_data_dir(representation, variant)
    elif regime == "dynamic":
        case_dir = dynamic_data_dir(variant)
    else:
        raise ValueError(f"Unknown regime: {regime}")

    discovered_out = discovered_dir(
        regime=regime, representation=representation, variant=variant
    )
    metrics_out = metrics_dir(
        regime=regime, representation=representation, variant=variant
    )

    run_discovery_for_study(
        case_dir,
        algorithms=algorithms,
        output_dir=discovered_out,
        n_runs=n_runs,
        base_seed=base_seed,
        skip_existing=skip_existing,
    )

    evaluate_study(
        discovered_out,
        metrics_root=metrics_out,
        gt_root=ground_truth_dir("ground_truth"),
        re_root=ground_truth_dir("reasonable_edges"),
        algorithms=algorithms.keys(),
        threshold=threshold,
    )
    return metrics_out
