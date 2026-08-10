#!/usr/bin/env python
"""Run the August 2026 dynamic sampling-rate by response-count factorial study.

The full design is a matched 5 x 7 grid: within each run, response sets are
nested and all sampling conditions are downsampled from the same noisy
500-sample trajectories. ``run`` performs generation, discovery, metric
summarisation, and plotting; ``all`` is an alias.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn.preprocessing import StandardScaler

from causal_smd.algorithms import run_dynamic_algorithm
from causal_smd.data_generation import DYNAMIC_HEADER
from causal_smd.ground_truth import build_ground_truth
from causal_smd.metrics_supervised import compute_supervised_metrics
from causal_smd.metrics_unsupervised import compute_unsupervised_metrics
from causal_smd.smd import solve_smd_system

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "dynamic" / "factorial"
RESULTS_DIR = REPO_ROOT / "results" / "discovered_graphs" / "dynamic" / "factorial"
METRICS_DIR = REPO_ROOT / "results" / "metrics" / "dynamic" / "factorial"
FIGURE_DIR = REPO_ROOT / "figures" / "09_dynamic_factorial"

RESPONSE_LEVELS = (5, 10, 20, 40, 100)
SAMPLE_LEVELS = (5, 10, 25, 50, 100, 200, 500)
QUICK_RESPONSE_LEVELS = (5, 10)
QUICK_SAMPLE_LEVELS = (10, 100)
RUNS = 20
TIME_END = 20.0
NOISE_STANDARD_DEVIATION = 0.1
BASE_SEED = 20260806
REFERENCE_SAMPLE_COUNT = max(SAMPLE_LEVELS)

# The legacy study deliberately excludes x_0, v_0, and their initial derived
# columns before dynamic discovery, yielding an 8-variable / 16-lag-node graph.
DYNAMIC_COLUMNS = ("m", "c", "k", "x_n", "v_n", "kx_n", "cv_n", "a_n")
ALGORITHMS = ("DYNOTEARS", "PCMCI", "VARLiNGAM")
ALGORITHM_PARAMS = {
    "DYNOTEARS": {"p": 1, "w_threshold": 0.3},
    "PCMCI": {"tau_max": 1},
    "VARLiNGAM": {"lags": 1},
}
METRICS_TO_PLOT = ("F1", "FPR", "Sparsity", "RootEdgeRecall", "DynamicEdgeRecall")
METRIC_FILE_SLUGS = {
    "F1": "f1",
    "FPR": "fpr",
    "Sparsity": "sparsity",
    "RootEdgeRecall": "root_edge_recall",
    "DynamicEdgeRecall": "dynamic_edge_recall",
}
ALGORITHM_DISPLAY = {
    "DYNOTEARS": "DyNOTEARS",
    "PCMCI": "PCMCI",
    "VARLiNGAM": "VAR-LiNGAM",
}
ALGORITHM_COLORS = {
    "DYNOTEARS": "#aec7e8",
    "PCMCI": "#ffbb78",
    "VARLiNGAM": "#98df8a",
}
ALGORITHM_MARKERS = {"DYNOTEARS": "o", "PCMCI": "s", "VARLiNGAM": "^"}
ROOT_NODE_INDICES = (0, 1, 2, 3, 4)
DYNAMIC_NODE_INDICES = (8, 9, 10, 11, 12)


def _levels(quick: bool) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if quick:
        return QUICK_RESPONSE_LEVELS, QUICK_SAMPLE_LEVELS
    return RESPONSE_LEVELS, SAMPLE_LEVELS


def _cell_dir(base: Path, responses: int, samples: int) -> Path:
    return base / f"responses_{responses:03d}_samples_{samples:03d}"


def _run_dir(base: Path, responses: int, samples: int, run: int) -> Path:
    return _cell_dir(base, responses, samples) / f"run_{run:02d}"


def _sample_response_parameters(
    rng: np.random.Generator,
) -> tuple[float, float, float, float, float]:
    return rng.uniform(0.5, 2.0), 1.0, 1.0, rng.uniform(), rng.uniform()


def _simulate_reference_responses(
    rng: np.random.Generator, *, max_responses: int
) -> list[np.ndarray]:
    """Simulate one maximum-resolution noisy response pool for a matched run."""
    time = np.linspace(0.0, TIME_END, REFERENCE_SAMPLE_COUNT)
    responses: list[np.ndarray] = []
    for _ in range(max_responses):
        m, c, k, x0, v0 = _sample_response_parameters(rng)
        static = np.array([m, c, k, x0, v0, k * x0, c * v0, (-k * x0 - c * v0) / m])
        response = solve_smd_system(m, c, k, time, (x0, v0))
        full_response = np.hstack([np.tile(static, (len(time), 1)), response])
        noise = rng.normal(
            loc=1.0, scale=NOISE_STANDARD_DEVIATION, size=full_response.shape
        )
        responses.append(full_response * noise)
    return responses


def _downsample_response(response: np.ndarray, sample_count: int) -> np.ndarray:
    indices = np.rint(np.linspace(0, len(response) - 1, sample_count)).astype(int)
    if len(np.unique(indices)) != sample_count:
        raise ValueError("Downsampling produced duplicate time indices.")
    return response[indices]


def manipulate_dynamic_matrix(matrix: np.ndarray, algorithm: str) -> np.ndarray:
    """Port the legacy dynamic 16x16-to-13x13 evaluation transformation exactly."""
    matrix = np.asarray(matrix)
    if algorithm not in ALGORITHMS:
        return matrix
    if matrix.shape != (16, 16):
        raise ValueError(
            f"{algorithm} result must be a 16x16 lag matrix before manipulation; "
            f"got {matrix.shape}."
        )
    n_vars = matrix.shape[0] // 2
    transformed = matrix.copy()
    transformed[0:3, n_vars:] = matrix[n_vars : n_vars + 3, n_vars:]
    transformed = np.delete(transformed, np.s_[n_vars : n_vars + 3], axis=0)
    return np.delete(transformed, np.s_[n_vars : n_vars + 3], axis=1)


def generate_datasets(*, runs: int, overwrite: bool, quick: bool) -> None:
    response_levels, sample_levels = _levels(quick)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    design = {
        "response_levels": response_levels,
        "sample_levels": sample_levels,
        "runs": runs,
        "quick": quick,
        "time_end_seconds": TIME_END,
        "reference_sample_count": REFERENCE_SAMPLE_COUNT,
        "noise_standard_deviation": NOISE_STANDARD_DEVIATION,
        "base_seed": BASE_SEED,
        "varying_roots": ["m", "x_0", "v_0"],
        "fixed_parameters": {"c": 1.0, "k": 1.0},
        "note": (
            "Each run uses nested response sets. Every response is simulated once "
            "with 500 noisy samples; lower-rate cells are matched downsamplings."
        ),
    }
    (DATA_DIR / "design.json").write_text(json.dumps(design, indent=2) + "\n")

    for run in range(1, runs + 1):
        pending = [
            (responses, samples)
            for responses in response_levels
            for samples in sample_levels
            if overwrite
            or not (_run_dir(DATA_DIR, responses, samples, run) / "time_series_data.csv").exists()
        ]
        if not pending:
            print(f"Skipping generation for run {run}/{runs}: all cells exist.")
            continue
        # Reusing this seed makes a partially generated run reproducible.
        pool = _simulate_reference_responses(
            np.random.default_rng(BASE_SEED + run),
            max_responses=max(response_levels),
        )
        for responses, samples in pending:
            output = _run_dir(DATA_DIR, responses, samples, run) / "time_series_data.csv"
            output.parent.mkdir(parents=True, exist_ok=True)
            stacked = np.vstack(
                [_downsample_response(response, samples) for response in pool[:responses]]
            )
            pd.DataFrame(stacked, columns=DYNAMIC_HEADER).to_csv(output, index=False)
        print(f"Generated {len(pending)} cell(s) for run {run}/{runs}.")


def _missing_outputs(output_dir: Path, input_path: Path | None = None) -> list[str]:
    missing: list[str] = []
    for algorithm in ALGORITHMS:
        path = output_dir / f"{algorithm}.csv"
        stale = (
            input_path is not None
            and input_path.exists()
            and path.exists()
            and path.stat().st_mtime_ns < input_path.stat().st_mtime_ns
        )
        if not path.exists() or path.stat().st_size == 0 or stale:
            missing.append(algorithm)
    return missing


def report_status(*, runs: int, quick: bool) -> bool:
    response_levels, sample_levels = _levels(quick)
    missing_data: list[tuple[int, int, int]] = []
    missing_results: list[tuple[int, int, int, list[str]]] = []
    for responses in response_levels:
        for samples in sample_levels:
            for run in range(1, runs + 1):
                input_path = _run_dir(DATA_DIR, responses, samples, run) / "time_series_data.csv"
                if not input_path.exists():
                    missing_data.append((responses, samples, run))
                missing = _missing_outputs(
                    _run_dir(RESULTS_DIR, responses, samples, run), input_path
                )
                if missing:
                    missing_results.append((responses, samples, run, missing))
    expected = len(response_levels) * len(sample_levels) * runs
    missing_count = sum(len(item[3]) for item in missing_results)
    print(f"Datasets: {expected - len(missing_data)}/{expected} complete.")
    print(
        f"Algorithm outputs: {expected * len(ALGORITHMS) - missing_count}/"
        f"{expected * len(ALGORITHMS)} complete."
    )
    for responses, samples, run, algorithms in missing_results:
        print(
            f"  Missing {responses} responses x {samples} samples, run {run}: "
            f"{', '.join(algorithms)}"
        )
    return not missing_data and not missing_results


def analyse_datasets(*, runs: int, overwrite: bool, quick: bool) -> None:
    response_levels, sample_levels = _levels(quick)
    for responses in response_levels:
        for samples in sample_levels:
            for run in range(1, runs + 1):
                input_path = _run_dir(DATA_DIR, responses, samples, run) / "time_series_data.csv"
                if not input_path.exists():
                    raise FileNotFoundError(
                        f"Missing {input_path}; run the generate command first."
                    )
                output_dir = _run_dir(RESULTS_DIR, responses, samples, run)
                pending = list(ALGORITHMS) if overwrite else _missing_outputs(output_dir, input_path)
                if not pending:
                    continue
                output_dir.mkdir(parents=True, exist_ok=True)
                frame = pd.read_csv(input_path)[list(DYNAMIC_COLUMNS)]
                scaled = pd.DataFrame(
                    StandardScaler().fit_transform(frame), columns=DYNAMIC_COLUMNS
                )
                for algorithm in pending:
                    output_path = output_dir / f"{algorithm}.csv"
                    if output_path.exists():
                        output_path.unlink()
                    print(
                        f"Running {algorithm}: {responses} responses x {samples} samples, "
                        f"run {run}."
                    )
                    matrix, labels = run_dynamic_algorithm(
                        algorithm,
                        scaled,
                        params=ALGORITHM_PARAMS[algorithm],
                        seed=42 * run,
                    )
                    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(output_path)


def _edge_recall_for_pairs(
    discovered: np.ndarray,
    ground_truth: np.ndarray,
    eligible_pair: Callable[[int, int], bool],
) -> float:
    predicted = discovered >= 0.5
    reference = ground_truth != 0
    tp = fn = 0
    for source in range(ground_truth.shape[0]):
        for target in range(source + 1, ground_truth.shape[1]):
            if not eligible_pair(source, target):
                continue
            if not (reference[source, target] or reference[target, source]):
                continue
            if predicted[source, target] or predicted[target, source]:
                tp += 1
            else:
                fn += 1
    return np.nan if tp + fn == 0 else tp / (tp + fn)


def _mean_abs_lag1_autocorrelation(
    path: Path, *, responses: int, samples: int
) -> float:
    frame = pd.read_csv(path)[["x_n", "v_n", "kx_n", "cv_n", "a_n"]]
    values = frame.to_numpy().reshape(responses, samples, frame.shape[1])
    correlations: list[float] = []
    for response in values:
        for feature in range(response.shape[1]):
            value = np.corrcoef(response[:-1, feature], response[1:, feature])[0, 1]
            if np.isfinite(value):
                correlations.append(abs(value))
    return float(np.mean(correlations))


def collect_metrics(*, runs: int, quick: bool) -> pd.DataFrame:
    response_levels, sample_levels = _levels(quick)
    ground_truth = build_ground_truth({"m", "x_0", "v_0"})
    records: list[dict[str, float | int | str]] = []
    for responses in response_levels:
        for samples in sample_levels:
            for run in range(1, runs + 1):
                input_path = _run_dir(DATA_DIR, responses, samples, run) / "time_series_data.csv"
                autocorrelation = _mean_abs_lag1_autocorrelation(
                    input_path, responses=responses, samples=samples
                )
                for algorithm in ALGORITHMS:
                    path = _run_dir(RESULTS_DIR, responses, samples, run) / f"{algorithm}.csv"
                    if not path.exists():
                        continue
                    raw = pd.read_csv(path, index_col=0).to_numpy(dtype=float)
                    discovered = manipulate_dynamic_matrix(raw, algorithm)
                    all_scores = compute_supervised_metrics(discovered, ground_truth)
                    # The legacy factorial plots use undirected edge metrics.
                    scores = {
                        metric: all_scores[f"{metric}_undirected"]
                        for metric in ("F1", "TPR", "FPR", "FDR", "SHD")
                    }
                    sparsity = compute_unsupervised_metrics(discovered)["sparsity"]
                    records.append(
                        {
                            "algorithm": algorithm,
                            "num_responses": responses,
                            "samples_per_response": samples,
                            "total_rows": responses * samples,
                            "sampling_rate_hz": (samples - 1) / TIME_END,
                            "MeanAbsLag1Autocorrelation": autocorrelation,
                            "RootEdgeRecall": _edge_recall_for_pairs(
                                discovered,
                                ground_truth,
                                lambda source, target: (
                                    source in ROOT_NODE_INDICES
                                    or target in ROOT_NODE_INDICES
                                ),
                            ),
                            "DynamicEdgeRecall": _edge_recall_for_pairs(
                                discovered,
                                ground_truth,
                                lambda source, target: (
                                    source in DYNAMIC_NODE_INDICES
                                    and target in DYNAMIC_NODE_INDICES
                                ),
                            ),
                            "run": run,
                            **scores,
                            "Sparsity": sparsity,
                        }
                    )
    if not records:
        raise FileNotFoundError(f"No completed results found below {RESULTS_DIR}.")
    return pd.DataFrame.from_records(records)


def _setup_style() -> None:
    sns.set_theme(style="whitegrid")
    plt.rc("font", size=8)
    plt.rc("axes", titlesize=9, labelsize=8)
    plt.rc("xtick", labelsize=7)
    plt.rc("ytick", labelsize=7)
    plt.rc("legend", fontsize=7)


def _save(figure: plt.Figure, filename: str) -> Path:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / filename
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def _marginal_summary(
    metrics: pd.DataFrame, *, x_column: str, metric: str
) -> pd.DataFrame:
    per_run = metrics.groupby(["algorithm", "run", x_column], as_index=False)[metric].mean()
    summary = (
        per_run.groupby(["algorithm", x_column])[metric]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary["ci95"] = 1.96 * summary["std"] / np.sqrt(summary["count"])
    return summary


def _plot_curve(
    axis: plt.Axes,
    data: pd.DataFrame,
    *,
    algorithm: str,
    x_column: str,
) -> None:
    x = data[x_column].to_numpy(dtype=float)
    mean = data["mean"].to_numpy(dtype=float)
    ci = data["ci95"].fillna(0).to_numpy(dtype=float)
    color = ALGORITHM_COLORS[algorithm]
    axis.plot(
        x,
        mean,
        color=color,
        marker=ALGORITHM_MARKERS[algorithm],
        linewidth=2.2,
        markersize=7,
        alpha=0.95,
        label=ALGORITHM_DISPLAY[algorithm],
    )
    axis.fill_between(x, mean - ci, mean + ci, color=color, alpha=0.18, linewidth=0)


def _plot_metric_heatmaps(
    summary: pd.DataFrame,
    metric: str,
    response_levels: tuple[int, ...],
    sample_levels: tuple[int, ...],
) -> Path:
    _setup_style()
    figure, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), sharey=True)
    value_column = f"{metric}_mean"
    for axis, algorithm in zip(axes, ALGORITHMS):
        matrix = (
            summary[summary["algorithm"] == algorithm]
            .pivot(
                index="num_responses",
                columns="samples_per_response",
                values=value_column,
            )
            .reindex(index=list(reversed(response_levels)), columns=sample_levels)
        )
        cmap = LinearSegmentedColormap.from_list(
            f"{algorithm}_{metric}", ["#ffffff", ALGORITHM_COLORS[algorithm]]
        )
        sns.heatmap(
            matrix,
            ax=axis,
            annot=True,
            fmt=".3f",
            annot_kws={"fontsize": 5.5},
            cmap=cmap,
            vmin=float(summary[value_column].min()),
            vmax=float(summary[value_column].max()),
            cbar=True,
            cbar_kws={"shrink": 0.76},
        )
        axis.set_title(ALGORITHM_DISPLAY[algorithm])
        axis.set_xlabel(r"Time samples per response, $N_t$")
        axis.set_ylabel(
            r"System responses, $N_{\mathrm{resp}}$" if axis is axes[0] else ""
        )
    figure.tight_layout()
    return _save(figure, f"dynamic_factorial_{METRIC_FILE_SLUGS[metric]}.svg")


def _plot_marginal_curves(
    metrics: pd.DataFrame,
    *,
    x_column: str,
    panels: tuple[tuple[str, str], ...],
    filename: str,
) -> Path:
    _setup_style()
    figure, axes = plt.subplots(1, len(panels), figsize=(7.1, 2.55))
    axes_array = np.atleast_1d(axes)
    ticks = sorted(metrics[x_column].unique())
    for axis, (metric, ylabel) in zip(axes_array, panels):
        summary = _marginal_summary(metrics, x_column=x_column, metric=metric)
        for algorithm in ALGORITHMS:
            _plot_curve(
                axis,
                summary[summary["algorithm"] == algorithm],
                algorithm=algorithm,
                x_column=x_column,
            )
        axis.set_xscale("log")
        axis.set_xticks(ticks)
        axis.set_xticklabels([str(value) for value in ticks])
        axis.set_xlabel(
            r"Time samples per response, $N_t$"
            if x_column == "samples_per_response"
            else r"System responses, $N_{\mathrm{resp}}$"
        )
        axis.set_ylabel(ylabel)
        axis.grid(True, which="both", alpha=0.25)
    axes_array[0].legend(frameon=True)
    figure.tight_layout()
    return _save(figure, filename)


def _plot_fixed_budget(metrics: pd.DataFrame) -> Path:
    _setup_style()
    fixed = metrics[metrics["total_rows"] == 1000]
    figure, axes = plt.subplots(1, 2, figsize=(7.1, 2.8))
    if fixed.empty:
        for axis in axes:
            axis.text(0.5, 0.5, "No 1,000-row cell in this design", ha="center")
            axis.set_axis_off()
    else:
        lookup = (
            fixed[["num_responses", "samples_per_response"]]
            .drop_duplicates()
            .set_index("num_responses")["samples_per_response"]
            .to_dict()
        )
        for axis, (metric, ylabel) in zip(
            axes,
            (("FPR", "False positive rate"), ("RootEdgeRecall", "Root-variable edge recall")),
        ):
            summary = _marginal_summary(fixed, x_column="num_responses", metric=metric)
            for algorithm in ALGORITHMS:
                _plot_curve(
                    axis,
                    summary[summary["algorithm"] == algorithm],
                    algorithm=algorithm,
                    x_column="num_responses",
                )
            ticks = sorted(lookup)
            axis.set_xscale("log")
            axis.set_xticks(ticks)
            axis.set_xticklabels([f"{r}\n($N_t={lookup[r]}$)" for r in ticks])
            axis.set_xlabel(r"$N_{\mathrm{resp}}$ at 1,000 total rows")
            axis.set_ylabel(ylabel)
        axes[0].legend(frameon=True)
    figure.tight_layout()
    return _save(figure, "dynamic_factorial_fixed_budget.svg")


def _plot_fpr_vs_autocorrelation(metrics: pd.DataFrame) -> Path:
    _setup_style()
    means = metrics.groupby(
        ["algorithm", "num_responses", "samples_per_response"], as_index=False
    )[["FPR", "MeanAbsLag1Autocorrelation"]].mean()
    figure, axis = plt.subplots(figsize=(3.35, 2.55))
    for algorithm in ALGORITHMS:
        data = means[means["algorithm"] == algorithm]
        x, y = data["MeanAbsLag1Autocorrelation"].to_numpy(), data["FPR"].to_numpy()
        axis.scatter(
            x,
            y,
            marker="^",
            facecolors="none",
            edgecolors=ALGORITHM_COLORS[algorithm],
            linewidths=1.4,
            alpha=0.8,
            label=ALGORITHM_DISPLAY[algorithm],
        )
        if len(np.unique(x)) > 1:
            slope, intercept = np.polyfit(x, y, 1)
            line_x = np.linspace(x.min(), x.max(), 100)
            axis.plot(
                line_x,
                slope * line_x + intercept,
                color=ALGORITHM_COLORS[algorithm],
                linestyle="--",
                linewidth=2,
            )
    axis.set_xlabel("Mean absolute lag-one autocorrelation")
    axis.set_ylabel("False positive rate")
    axis.legend(frameon=True)
    figure.tight_layout()
    return _save(figure, "dynamic_factorial_fpr_vs_autocorrelation.svg")


def _plot_nyquist_f1(metrics: pd.DataFrame) -> Path:
    _setup_style()
    low_rate = metrics[metrics["samples_per_response"].isin((5, 10, 25))]
    figure, axis = plt.subplots(figsize=(3.35, 2.55))
    summary = _marginal_summary(low_rate, x_column="samples_per_response", metric="F1")
    for algorithm in ALGORITHMS:
        _plot_curve(
            axis,
            summary[summary["algorithm"] == algorithm],
            algorithm=algorithm,
            x_column="samples_per_response",
        )
    axis.axvspan(4.5, 10, color="#7f7f7f", alpha=0.1)
    axis.axvline(10, color="#7f7f7f", linestyle=":", linewidth=1.5)
    axis.set_xticks(sorted(low_rate["samples_per_response"].unique()))
    axis.set_xlabel(r"Time samples per response, $N_t$")
    axis.set_ylabel("F1 score")
    axis.legend(frameon=False)
    figure.tight_layout()
    return _save(figure, "dynamic_factorial_nyquist_f1.svg")


def _plot_edge_recall_tradeoff(metrics: pd.DataFrame) -> Path:
    _setup_style()
    means = metrics.groupby(
        ["algorithm", "num_responses", "samples_per_response"], as_index=False
    )[["RootEdgeRecall", "DynamicEdgeRecall"]].mean()
    figure, axis = plt.subplots(figsize=(3.35, 2.55))
    for algorithm in ALGORITHMS:
        data = means[means["algorithm"] == algorithm]
        axis.scatter(
            data["RootEdgeRecall"],
            data["DynamicEdgeRecall"],
            s=35 + 1.2 * data["num_responses"],
            marker="^",
            facecolors="none",
            edgecolors=ALGORITHM_COLORS[algorithm],
            linewidths=1.4,
            alpha=0.8,
            label=ALGORITHM_DISPLAY[algorithm],
        )
    axis.set_xlabel("Root-variable edge recall")
    axis.set_ylabel("Dynamic-variable edge recall")
    axis.legend(frameon=False)
    figure.tight_layout()
    return _save(figure, "dynamic_factorial_edge_recall_tradeoff.svg")


def summarise_results(*, runs: int, quick: bool) -> None:
    metrics = collect_metrics(runs=runs, quick=quick)
    metric_columns = [
        "F1",
        "TPR",
        "FPR",
        "FDR",
        "SHD",
        "Sparsity",
        "MeanAbsLag1Autocorrelation",
        "RootEdgeRecall",
        "DynamicEdgeRecall",
    ]
    summary = (
        metrics.groupby(["algorithm", "num_responses", "samples_per_response"])[
            metric_columns
        ]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary.columns = [
        "_".join(part for part in column if part)
        for column in summary.columns.to_flat_index()
    ]
    for metric in metric_columns:
        summary[f"{metric}_ci95"] = (
            1.96 * summary[f"{metric}_std"] / np.sqrt(summary[f"{metric}_count"])
        )
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_DIR / "factorial_metrics_by_run.csv", index=False)
    summary.to_csv(METRICS_DIR / "factorial_metrics_summary.csv", index=False)

    response_levels, sample_levels = _levels(quick)
    paths = [
        *[
            _plot_metric_heatmaps(summary, metric, response_levels, sample_levels)
            for metric in METRICS_TO_PLOT
        ],
        _plot_marginal_curves(
            metrics,
            x_column="samples_per_response",
            panels=(
                ("F1", "F1 score"),
                ("FPR", "False positive rate"),
                ("Sparsity", "Graph sparsity"),
            ),
            filename="dynamic_factorial_sampling_rate_curves.svg",
        ),
        _plot_marginal_curves(
            metrics,
            x_column="num_responses",
            panels=(
                ("RootEdgeRecall", "Root-variable edge recall"),
                ("F1", "F1 score"),
            ),
            filename="dynamic_factorial_response_count_curves.svg",
        ),
        _plot_fixed_budget(metrics),
        _plot_fpr_vs_autocorrelation(metrics),
        _plot_nyquist_f1(metrics),
        _plot_edge_recall_tradeoff(metrics),
    ]
    for path in paths:
        print(f"Wrote {path}.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("generate", "analyse", "summarise", "status", "run", "all")
    )
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate datasets and rerun existing or stale algorithm outputs.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use one run on a 2x2 smoke grid (implies --runs 1).",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    runs = 1 if args.quick else args.runs
    if runs < 1:
        raise ValueError("--runs must be at least 1.")
    run_all = args.command in {"run", "all"}
    if args.command == "generate" or run_all:
        generate_datasets(runs=runs, overwrite=args.overwrite, quick=args.quick)
    if args.command == "analyse" or run_all:
        analyse_datasets(runs=runs, overwrite=args.overwrite, quick=args.quick)
    if args.command == "status":
        report_status(runs=runs, quick=args.quick)
        return
    if args.command == "summarise" or run_all:
        if run_all and not report_status(runs=runs, quick=args.quick):
            raise RuntimeError("Analysis is incomplete; plotting was not run.")
        summarise_results(runs=runs, quick=args.quick)


if __name__ == "__main__":
    main()
