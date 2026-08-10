"""Focused tests for the dynamic factorial study's pure helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "09_dynamic_factorial.py"
SPEC = importlib.util.spec_from_file_location("dynamic_factorial", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
dynamic_factorial = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dynamic_factorial)


def test_legacy_dynamic_matrix_manipulation_is_exact() -> None:
    matrix = np.arange(16 * 16).reshape(16, 16)

    actual = dynamic_factorial.manipulate_dynamic_matrix(matrix, "PCMCI")

    expected = matrix.copy()
    expected[0:3, 8:] = matrix[8:11, 8:]
    expected = np.delete(expected, np.s_[8:11], axis=0)
    expected = np.delete(expected, np.s_[8:11], axis=1)
    assert actual.shape == (13, 13)
    np.testing.assert_array_equal(actual, expected)


def test_dynamic_matrix_manipulation_rejects_nonlegacy_shape() -> None:
    with pytest.raises(ValueError, match="16x16"):
        dynamic_factorial.manipulate_dynamic_matrix(np.zeros((13, 13)), "DYNOTEARS")


def test_quick_design_is_one_run_two_by_two_grid() -> None:
    responses, samples = dynamic_factorial._levels(quick=True)

    assert responses == (5, 10)
    assert samples == (10, 100)
    assert len(responses) * len(samples) == 4


def test_downsampling_keeps_endpoints_and_requested_count() -> None:
    response = np.arange(500 * 2).reshape(500, 2)

    sampled = dynamic_factorial._downsample_response(response, 25)

    assert sampled.shape == (25, 2)
    np.testing.assert_array_equal(sampled[0], response[0])
    np.testing.assert_array_equal(sampled[-1], response[-1])


def test_quick_summary_writes_all_eleven_svg_plots(tmp_path, monkeypatch) -> None:
    records = []
    for algorithm_index, algorithm in enumerate(dynamic_factorial.ALGORITHMS):
        for responses in dynamic_factorial.QUICK_RESPONSE_LEVELS:
            for samples in dynamic_factorial.QUICK_SAMPLE_LEVELS:
                value = 0.1 + algorithm_index * 0.1 + responses / 1000 + samples / 10000
                records.append(
                    {
                        "algorithm": algorithm,
                        "num_responses": responses,
                        "samples_per_response": samples,
                        "total_rows": responses * samples,
                        "sampling_rate_hz": (samples - 1) / dynamic_factorial.TIME_END,
                        "MeanAbsLag1Autocorrelation": value,
                        "RootEdgeRecall": value,
                        "DynamicEdgeRecall": value,
                        "run": 1,
                        "F1": value,
                        "TPR": value,
                        "FPR": value,
                        "FDR": value,
                        "SHD": value,
                        "Sparsity": value,
                    }
                )
    metrics = pd.DataFrame(records)
    figure_dir = tmp_path / "figures"
    metrics_dir = tmp_path / "metrics"
    monkeypatch.setattr(dynamic_factorial, "FIGURE_DIR", figure_dir)
    monkeypatch.setattr(dynamic_factorial, "METRICS_DIR", metrics_dir)
    monkeypatch.setattr(
        dynamic_factorial,
        "collect_metrics",
        lambda *, runs, quick: metrics,
    )

    dynamic_factorial.summarise_results(runs=1, quick=True)

    assert len(list(figure_dir.glob("*.svg"))) == 11
    assert (metrics_dir / "factorial_metrics_by_run.csv").exists()
    assert (metrics_dir / "factorial_metrics_summary.csv").exists()
