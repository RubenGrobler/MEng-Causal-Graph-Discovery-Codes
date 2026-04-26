"""Synthetic spring-mass-damper data generation.

Reproduces the dataset construction described in Chapter 4 of the thesis.
For each non-empty subset of the five varying parameters {m, c, k, x_0, v_0}:

- one **static** CSV per representation (envelope / rms_kurt / rms_kurt_sc):
  ``n_responses`` rows, each row a randomly drawn parameter combination plus
  the static feature representation of the simulated response.

- one **dynamic** CSV: a single randomly drawn parameter combination, with
  ``n_responses`` system responses concatenated into a long time series of
  ``n_responses * samples_per_response`` rows; ``DYNAMIC_HEADER`` columns.

Multiplicative Gaussian noise (eps ~ N(noise_mean, noise_scale)) is applied
independently to BOTH the static parameters and the response samples.

All numerical defaults come from ``configs/thesis_defaults.yaml``; nothing is
hard-coded here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from causal_smd.config import ThesisConfig
from causal_smd.features import (
    REPRESENTATIONS,
    compute_response_features,
    feature_column_names,
)
from causal_smd.ground_truth import (
    VARIABLE_PARAMETERS,
    all_varying_subsets,
    build_ground_truth,
    build_reasonable_edges,
    case_filename_stem,
    save_adjacency_csv,
)
from causal_smd.io_utils import (
    dynamic_data_dir,
    ensure_dir,
    ground_truth_dir,
    static_data_dir,
)
from causal_smd.smd import solve_smd_system

DYNAMIC_HEADER: tuple[str, ...] = (
    "m", "c", "k", "x_0", "v_0", "kx_0", "cv_0", "a_0",
    "x_n", "v_n", "kx_n", "cv_n", "a_n",
)


@dataclass(frozen=True)
class DatasetSpec:
    """Defines one dataset to generate."""

    n_responses: int
    samples_per_response: int
    variant: str | None = None  # e.g. "sparsity_n=200", "composition_5x200"


def _draw_parameters(
    rng: np.random.Generator, varied: Iterable[str], cfg: ThesisConfig
) -> tuple[float, float, float, float, float]:
    """Sample (m, c, k, x_0, v_0). Non-varied parameters use their defaults."""
    varied_set = set(varied)
    out: list[float] = []
    for name in VARIABLE_PARAMETERS:
        rng_spec = cfg.parameters[name]
        if name in varied_set:
            out.append(float(rng.uniform(rng_spec.low, rng_spec.high)))
        else:
            out.append(float(rng_spec.default))
    return tuple(out)  # type: ignore[return-value]


def _multiplicative_noise(
    rng: np.random.Generator, shape: tuple[int, ...], cfg: ThesisConfig
) -> np.ndarray:
    return rng.normal(loc=cfg.noise_mean, scale=cfg.noise_scale, size=shape)


def _time_grid(samples: int, cfg: ThesisConfig) -> tuple[np.ndarray, float]:
    t = np.linspace(0.0, cfg.duration_seconds, samples)
    dt = float(t[1] - t[0])
    return t, dt


def generate_static_dataset(
    cfg: ThesisConfig,
    spec: DatasetSpec,
    varied: Iterable[str],
    representation: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Build one static-feature CSV row per response.

    Each row: 5 sampled physical params (m, c, k, x_0, v_0), 3 derived
    initial conditions (kx_0, cv_0, a_0), and the static feature
    representation of [x, v, kx, cv, a] over the simulated 20s response.
    """
    t, dt = _time_grid(spec.samples_per_response, cfg)
    rows: list[np.ndarray] = []

    for _ in range(spec.n_responses):
        m, c, k, x0, v0 = _draw_parameters(rng, varied, cfg)
        kx0 = k * x0
        cv0 = c * v0
        a0 = -(kx0 + cv0) / m
        static_block = np.array([m, c, k, x0, v0, kx0, cv0, a0])

        response = solve_smd_system(m, c, k, t, (x0, v0))
        response_noise = _multiplicative_noise(rng, response.shape, cfg)
        response_noisy = response * response_noise
        static_noise = _multiplicative_noise(rng, static_block.shape, cfg)
        static_noisy = static_block * static_noise

        feats = compute_response_features(response_noisy, dt, representation)
        rows.append(np.concatenate([static_noisy, feats]))

    columns = feature_column_names(representation)
    return pd.DataFrame(np.vstack(rows), columns=columns)


def generate_dynamic_dataset(
    cfg: ThesisConfig,
    spec: DatasetSpec,
    varied: Iterable[str],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Build one dynamic CSV: ``n_responses`` system responses stacked.

    For dynamic algorithms a single random parameter set is drawn per
    *response*. The static parameters appear as constant columns repeated
    across each response's samples (with multiplicative noise).
    """
    t, dt = _time_grid(spec.samples_per_response, cfg)
    parts: list[np.ndarray] = []

    for _ in range(spec.n_responses):
        m, c, k, x0, v0 = _draw_parameters(rng, varied, cfg)
        kx0 = k * x0
        cv0 = c * v0
        a0 = -(kx0 + cv0) / m
        static_params = np.array([m, c, k, x0, v0, kx0, cv0, a0])

        response = solve_smd_system(m, c, k, t, (x0, v0))
        response_noise = _multiplicative_noise(rng, response.shape, cfg)
        response_noisy = response * response_noise

        static_block = np.tile(static_params, (spec.samples_per_response, 1))
        static_noise = _multiplicative_noise(rng, static_block.shape, cfg)
        static_noisy = static_block * static_noise

        parts.append(np.hstack([static_noisy, response_noisy]))

    return pd.DataFrame(np.vstack(parts), columns=list(DYNAMIC_HEADER))


def generate_all_ground_truths(cfg: ThesisConfig, samples_label: int) -> None:
    """Write the 31 GT and RE adjacency CSVs to the shared ground-truth dir.

    *samples_label* is just used in the filename stems, so plotting tooling
    can find a case by its ``case_filename_stem`` regardless of which spec
    produced the data.
    """
    gt_dir = ensure_dir(ground_truth_dir("ground_truth"))
    re_dir = ensure_dir(ground_truth_dir("reasonable_edges"))

    for varied in all_varying_subsets():
        stem = case_filename_stem(varied, samples_label)
        case_gt_dir = ensure_dir(gt_dir / f"{stem}_adj_matrices")
        case_re_dir = ensure_dir(re_dir / f"{stem}_adj_matrices")

        gt = build_ground_truth(varied)
        re_ = build_reasonable_edges(gt)
        save_adjacency_csv(gt, case_gt_dir / "GROUND_TRUTH.csv")
        save_adjacency_csv(re_, case_re_dir / "GROUND_TRUTH.csv")


def generate_static_study(
    cfg: ThesisConfig,
    spec: DatasetSpec,
    representation: str,
    *,
    seed_offset: int = 0,
) -> Path:
    """Generate all 31 static CSVs for one (representation, spec) study.

    Returns the directory the CSVs were written to.
    """
    if representation not in REPRESENTATIONS:
        raise ValueError(f"Unknown representation: {representation}")
    out_dir = ensure_dir(static_data_dir(representation, spec.variant))

    for case_idx, varied in enumerate(all_varying_subsets()):
        rng = np.random.default_rng(cfg.seed + seed_offset + case_idx)
        df = generate_static_dataset(cfg, spec, varied, representation, rng)
        stem = case_filename_stem(varied, spec.n_responses * spec.samples_per_response)
        df.to_csv(out_dir / f"{stem}.csv", index=False)

    return out_dir


def generate_dynamic_study(
    cfg: ThesisConfig,
    spec: DatasetSpec,
    *,
    seed_offset: int = 0,
) -> Path:
    """Generate all 31 dynamic CSVs for one spec."""
    out_dir = ensure_dir(dynamic_data_dir(spec.variant))
    for case_idx, varied in enumerate(all_varying_subsets()):
        rng = np.random.default_rng(cfg.seed + seed_offset + case_idx + 10_000)
        df = generate_dynamic_dataset(cfg, spec, varied, rng)
        stem = case_filename_stem(varied, spec.n_responses * spec.samples_per_response)
        df.to_csv(out_dir / f"{stem}.csv", index=False)

    return out_dir
