# MEng-Causal-Discovery-Codes

Streamlined reproduction code for the MEng thesis:

> **Causal Graph Discovery Algorithms for Learning the Causal Structure of
> Multi-Time-Scale Dynamical Systems** (Ruben Grobler, University of Pretoria).

This repository contains only what is needed to reproduce the studies
presented in the thesis and consolidates the analysis pipeline.

## Important: Parameters are sourced from the thesis

All experimental parameters - time grid, parameter ranges, noise scale,
runs per case, sparsity sweep, dataset-composition variants - are pulled
from [`configs/thesis_defaults.yaml`](configs/thesis_defaults.yaml), which
encodes the values stated in:

- thesis Methodology Section 3.2 (testing setup, sparsity, composition)
- thesis Data Generation Section "Parameter range selection",
  Table `tab:ranges`
- thesis Data Generation Section "Incorporating both static and dynamic
  variables" for the multiplicative-noise scale

## Quick start

```bash
uv sync
uv run pytest                         # sanity tests
uv run scripts/01_generate_data.py    # create 31-case datasets + GTs
uv run scripts/02_feature_representation.py
uv run scripts/03_robustness.py
uv run scripts/04_supervised.py
uv run scripts/05_complexity.py
uv run scripts/06_sparsity.py
uv run scripts/07_unsupervised.py
uv run scripts/08_hyperparameter.py
uv run scripts/09_dynamic_factorial.py --quick run
```

For a fast end-to-end smoke test add `--quick` to scripts 02, 04 and 06
(uses 3 runs/case instead of the configured `runs_per_case = 20`).
The dynamic factorial script's `--quick` mode uses one matched run on a 2x2
response-count by sampling-rate grid.

## Repository layout

```
configs/        thesis_defaults.yaml + algorithms.yaml + hyperparameter_sweeps.yaml
src/causal_smd/ library code (importable via `uv run`)
scripts/        nine numbered entry points, one per thesis/paper study
tests/          pytest sanity checks
data/           (gitignored) generated CSV datasets
results/        (gitignored) discovered adjacency CSVs and metric tables
figures/        (gitignored) PNG/SVG outputs for the thesis
```

Library modules:

- `src/causal_smd/config.py`             - YAML loader + `ThesisConfig` dataclass
- `src/causal_smd/smd.py`                - SMD ODE + Hilbert envelope + features
- `src/causal_smd/features.py`           - envelope / RMS+kurt / RMS+kurt+SC
- `src/causal_smd/ground_truth.py`       - 13-node SCM, pruning, reasonable edges
- `src/causal_smd/data_generation.py`    - 31-case generator (static + dynamic)
- `src/causal_smd/algorithms.py`         - 12 algorithm wrappers + `FastPC`
- `src/causal_smd/metrics_supervised.py` - F1, TPR, FPR, FDR, SHD (directed + undirected)
- `src/causal_smd/metrics_unsupervised.py` - sparsity, entropy, APL, rank
- `src/causal_smd/pipeline.py`           - per-case discovery + evaluation orchestration
- `src/causal_smd/plotting.py`           - shared matplotlib style
- `src/causal_smd/io_utils.py`           - data/results/figures path conventions
- `scripts/09_dynamic_factorial.py`      - matched dynamic sampling/response grid

## Mapping: thesis study -> script

| Thesis section                   | Script                                  |
|----------------------------------|-----------------------------------------|
| Ch. 4 Data Generation            | `scripts/01_generate_data.py`           |
| Methodology Step 1: feature rep. | `scripts/02_feature_representation.py`  |
| Methodology Step 2: robustness   | `scripts/03_robustness.py`              |
| Methodology Step 3: supervised   | `scripts/04_supervised.py`              |
| Methodology Section 3.2.1: complexity | `scripts/05_complexity.py`         |
| Methodology Section 3.2.2: sparsity   | `scripts/06_sparsity.py`           |
| Methodology Section 3.2.3: unsupervised | `scripts/07_unsupervised.py`     |
| Methodology Section 3.3: hyperparam   | `scripts/08_hyperparameter.py`     |
| Aug. 10 dynamic factorial study       | `scripts/09_dynamic_factorial.py`  |

## Dynamic factorial study

The full August 10 study runs 20 matched repetitions of a 5x7 grid, with three
dynamic algorithms per cell (2,100 discovery fits). It can take many hours or
days depending on hardware. The pipeline is resumable; existing current
outputs are skipped unless `--overwrite` is supplied.

```bash
# One-run 2x2 end-to-end smoke grid
uv run scripts/09_dynamic_factorial.py run --quick

# Full study (generation, analysis, metrics, and all 11 SVG figures)
uv run scripts/09_dynamic_factorial.py run

# Stages can also be run or resumed independently
uv run scripts/09_dynamic_factorial.py generate --runs 20
uv run scripts/09_dynamic_factorial.py analyse --runs 20
uv run scripts/09_dynamic_factorial.py status --runs 20
uv run scripts/09_dynamic_factorial.py summarise --runs 20
```

Outputs are written to:

- generated datasets: `data/dynamic/factorial/`
- discovered graphs: `results/discovered_graphs/dynamic/factorial/`
- metric tables: `results/metrics/dynamic/factorial/`
- SVG figures: `figures/09_dynamic_factorial/`

## Algorithms

Twelve algorithms (Methodology Table `tab: models`):

- **Static**: PC, LiNGAM, DirectLiNGAM, NOTEARS, NOTEARS-MLP, GraNDAG,
  GOLEM, GAE, MCSL
- **Dynamic**: PCMCI, VAR-LiNGAM, DyNOTEARS

PC uses a vectorised in-house implementation (`FastPC` in
`algorithms.py`) that is ~3x faster than the gCastle reference at
identical numerical results.

## On the kurtosis convention

The thesis (eq. excess_kurtosis) defines excess kurtosis with the BIASED
sample moments, i.e. `(m4 / m2^2) - 3`. The implementation in
`src/causal_smd/smd.py::excess_kurtosis` calls
`scipy.stats.kurtosis(x, fisher=True, bias=True)` with both arguments
passed explicitly. `tests/test_smd.py::test_excess_kurtosis_pinned_to_biased_fisher`
asserts bit-equivalence with the first-principles formula, so the
convention cannot drift silently.

## Reasonable edges

The "reasonable-edges" matrix (used in `_RE`-suffixed supervised metrics)
is defined as the **transitive closure of the GT minus the GT itself**.
This implements the "less strict ground truth" referred to in the thesis
Methodology chapter: an algorithm that recovers the path
`x_0 -> kx_0 -> a_0` as a direct edge `x_0 -> a_0` is not penalised
under the GT+RE comparison.

This definition is principled, deterministic and independent of any
hand-curated reference matrix. It replaces the ad-hoc encoding used in
the legacy `codes/generated/ground_truths/.../generated_reasonable_edges_*`
directories.
