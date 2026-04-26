"""Generate the synthetic spring-mass-damper datasets for every thesis study.

Reproduces Chapter 4 (Data Generation) of the thesis.

Outputs:

- ``data/static/<representation>/`` : 31 envelope/RMS+kurt/RMS+kurt+SC case CSVs
- ``data/dynamic/`` : 31 dynamic case CSVs (default 10x100 = 1000 samples)
- ``data/dynamic/sparsity_n=<N>/`` : same 31 cases at varying total samples
- ``data/dynamic/composition_<R>x<S>/`` : composition study (5x200, 20x50)
- ``data/ground_truth/{ground_truth,reasonable_edges}/`` : 31 13x13 GT/RE pairs

All numerical defaults come from ``configs/thesis_defaults.yaml``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from causal_smd.config import load_config
from causal_smd.data_generation import (
    DatasetSpec,
    generate_all_ground_truths,
    generate_dynamic_study,
    generate_static_study,
)
from causal_smd.features import REPRESENTATIONS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=None, help="Path to thesis_defaults.yaml"
    )
    parser.add_argument(
        "--skip-sparsity",
        action="store_true",
        help="Skip the 5-tier sparsity sweep dataset (n in {100,200,500,1000,2000}).",
    )
    parser.add_argument(
        "--skip-composition",
        action="store_true",
        help="Skip the dataset-composition variants (5x200 and 20x50).",
    )
    parser.add_argument(
        "--representations",
        nargs="+",
        choices=list(REPRESENTATIONS),
        default=list(REPRESENTATIONS),
        help="Static feature representations to generate (default: all three).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    print("Generating ground-truth and reasonable-edge adjacency CSVs...")
    generate_all_ground_truths(cfg, samples_label=cfg.n_default_samples)

    default_spec = DatasetSpec(
        n_responses=cfg.default_n_responses,
        samples_per_response=cfg.default_samples_per_response,
        variant=None,
    )

    print(f"\n[default 1000-sample dynamic study] {default_spec}")
    generate_dynamic_study(cfg, default_spec)

    for rep in args.representations:
        print(f"\n[default static study: {rep}]")
        generate_static_study(cfg, default_spec, rep)

    if not args.skip_sparsity:
        print("\nGenerating sparsity sweep (dynamic + static for chosen representations)...")
        for n_total in cfg.sparsity_n_values:
            samples = max(1, n_total // cfg.default_n_responses)
            spec = DatasetSpec(
                n_responses=cfg.default_n_responses,
                samples_per_response=samples,
                variant=f"sparsity_n={n_total}",
            )
            print(f"  n={n_total} -> {spec}")
            generate_dynamic_study(cfg, spec, seed_offset=n_total)
            for rep in args.representations:
                generate_static_study(cfg, spec, rep, seed_offset=n_total)

    if not args.skip_composition:
        print("\nGenerating dataset-composition variants (dynamic only)...")
        for entry in cfg.composition:
            spec = DatasetSpec(
                n_responses=entry.n_responses,
                samples_per_response=entry.samples_per_response,
                variant=f"composition_{entry.n_responses}x{entry.samples_per_response}",
            )
            print(f"  {spec}")
            generate_dynamic_study(cfg, spec, seed_offset=10 * entry.n_responses)

    print("\nDone.")


if __name__ == "__main__":
    main()
