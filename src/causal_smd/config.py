"""Single point of truth for all thesis-derived experimental constants.

Loads ``configs/thesis_defaults.yaml`` (and optionally
``configs/algorithms.yaml``, ``configs/hyperparameter_sweeps.yaml``) into
plain dataclasses so every script reads the same values.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"


@dataclass(frozen=True)
class ParameterRange:
    default: float
    low: float
    high: float


@dataclass(frozen=True)
class CompositionEntry:
    n_responses: int
    samples_per_response: int

    @property
    def n_samples(self) -> int:
        return self.n_responses * self.samples_per_response


@dataclass(frozen=True)
class ThesisConfig:
    duration_seconds: float
    samples: int
    parameters: Mapping[str, ParameterRange]
    noise_mean: float
    noise_scale: float
    runs_per_case: int
    default_n_responses: int
    default_samples_per_response: int
    sparsity_n_values: tuple[int, ...]
    composition: tuple[CompositionEntry, ...]
    edge_density_pruning_threshold: float
    binarisation_threshold: float
    seed: int

    @property
    def n_default_samples(self) -> int:
        return self.default_n_responses * self.default_samples_per_response

    def parameter_names(self) -> tuple[str, ...]:
        return tuple(self.parameters.keys())


def load_config(path: str | Path | None = None) -> ThesisConfig:
    """Load ``configs/thesis_defaults.yaml`` (or the file at *path*)."""
    p = Path(path) if path else CONFIGS_DIR / "thesis_defaults.yaml"
    with open(p) as f:
        raw = yaml.safe_load(f)

    parameters = {
        name: ParameterRange(**values)
        for name, values in raw["parameter_ranges"].items()
    }
    composition = tuple(
        CompositionEntry(**entry) for entry in raw["dataset_composition"]
    )
    return ThesisConfig(
        duration_seconds=float(raw["time"]["duration_seconds"]),
        samples=int(raw["time"]["samples"]),
        parameters=parameters,
        noise_mean=float(raw["noise"]["multiplicative"]["mean"]),
        noise_scale=float(raw["noise"]["multiplicative"]["scale"]),
        runs_per_case=int(raw["runs_per_case"]),
        default_n_responses=int(raw["default_dataset"]["n_responses"]),
        default_samples_per_response=int(raw["default_dataset"]["samples_per_response"]),
        sparsity_n_values=tuple(int(v) for v in raw["sparsity_sweep"]["n_values"]),
        composition=composition,
        edge_density_pruning_threshold=float(
            raw["robustness"]["edge_density_pruning_threshold"]
        ),
        binarisation_threshold=float(raw["binarisation_threshold"]),
        seed=int(raw["seed"]),
    )


def load_algorithms_config(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load ``configs/algorithms.yaml``."""
    p = Path(path) if path else CONFIGS_DIR / "algorithms.yaml"
    with open(p) as f:
        return yaml.safe_load(f)


def load_hyperparameter_sweeps(
    path: str | Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load ``configs/hyperparameter_sweeps.yaml``."""
    p = Path(path) if path else CONFIGS_DIR / "hyperparameter_sweeps.yaml"
    with open(p) as f:
        return yaml.safe_load(f)
