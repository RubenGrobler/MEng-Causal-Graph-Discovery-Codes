"""Path conventions for data, results and figures.

The repo splits artifacts into three top-level gitignored trees:

- ``data/``    raw CSVs produced by ``scripts/01_generate_data.py``
- ``results/`` discovered adjacency matrices and metric tables produced by the
              analysis scripts
- ``figures/`` PNG/SVG/PDF outputs produced by the analysis scripts

A *study* is identified by:

- ``representation`` (``envelope`` | ``rms_kurt`` | ``rms_kurt_sc``)
- ``regime`` (``static`` | ``dynamic``) - whether the input data is the
  enveloped/static feature CSV or the time-series CSV
- optional ``variant`` (e.g. ``sparsity_n=200`` or ``composition_5x200``)

These are combined into directory names like
``data/static/rms_kurt_sc/<case_stem>.csv`` so each script can recompute its
inputs/outputs without ambiguity.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"
RESULTS_ROOT = REPO_ROOT / "results"
FIGURES_ROOT = REPO_ROOT / "figures"


def study_dir(
    root: Path,
    *,
    regime: str,
    representation: str | None = None,
    variant: str | None = None,
) -> Path:
    """Return ``root/regime[/representation][/variant]``."""
    p = root / regime
    if representation is not None:
        p = p / representation
    if variant is not None:
        p = p / variant
    return p


def static_data_dir(representation: str, variant: str | None = None) -> Path:
    return study_dir(DATA_ROOT, regime="static", representation=representation, variant=variant)


def dynamic_data_dir(variant: str | None = None) -> Path:
    return study_dir(DATA_ROOT, regime="dynamic", variant=variant)


def ground_truth_dir(regime: str = "shared") -> Path:
    """Ground-truth directory.

    GTs are independent of feature representation; we put them under
    ``data/ground_truth/`` so all studies can reuse them.
    """
    return DATA_ROOT / "ground_truth" / regime


def discovered_dir(
    *, regime: str, representation: str | None = None, variant: str | None = None
) -> Path:
    return study_dir(
        RESULTS_ROOT / "discovered_graphs",
        regime=regime,
        representation=representation,
        variant=variant,
    )


def metrics_dir(
    *, regime: str, representation: str | None = None, variant: str | None = None
) -> Path:
    return study_dir(
        RESULTS_ROOT / "metrics",
        regime=regime,
        representation=representation,
        variant=variant,
    )


def figure_dir(study: str) -> Path:
    """``figures/<study>/`` (e.g. ``figures/04_supervised``)."""
    return FIGURES_ROOT / study


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p
