"""Ground-truth structural causal model for the spring-mass-damper system.

This module encodes the 13-node SCM derived in Chapter 4 of the thesis:

    Node order:
        0: m       (mass, static)
        1: c       (damping, static)
        2: k       (stiffness, static)
        3: x_0     (initial displacement, IC)
        4: v_0     (initial velocity, IC)
        5: kx_0    (initial spring force, derived)
        6: cv_0    (initial damping force, derived)
        7: a_0     (initial acceleration, derived)
        8: x_n     (displacement at time n, dynamic response)
        9: v_n     (velocity at time n, dynamic response)
       10: kx_n    (spring force at time n, derived)
       11: cv_n    (damping force at time n, derived)
       12: a_n     (acceleration at time n, derived)

The full SCM has both *physics-driven static edges* (whose presence depends on
which parameters are varied) and *dynamic-evolution edges* (always present
because the system always evolves through time):

Physics-driven (kept only when their source parameter varies):
    m   -> a_0, a_n
    c   -> cv_0, cv_n
    k   -> kx_0, kx_n
    x_0 -> kx_0, x_n
    v_0 -> cv_0, x_n, v_n
    kx_0 -> a_0     (kept when x_0 OR k varies)
    cv_0 -> a_0     (kept when c OR v_0 varies)

Dynamic-evolution (always present):
    a_0  -> x_n, v_n
    x_n  -> kx_n
    v_n  -> cv_n
    kx_n -> a_n
    cv_n -> a_n

The pruned ground truth for a given subset of varied parameters
``S subseteq {m, c, k, x_0, v_0}`` is obtained by removing every conditional
edge whose enabling parameter(s) are not in ``S``.

Reasonable edges (RE) are the *transitive closure of the GT minus the GT
itself* - i.e. the descendants reachable through any path that are not
already direct edges. This implements the "less strict ground truth" used in
the GT+RE supervised metrics (see Methodology Sec. 3.1.3).
"""

from __future__ import annotations

import os
from itertools import combinations
from pathlib import Path
from typing import Iterable

import numpy as np

NODE_NAMES: tuple[str, ...] = (
    "m", "c", "k", "x_0", "v_0", "kx_0", "cv_0", "a_0",
    "x_n", "v_n", "kx_n", "cv_n", "a_n",
)
N_NODES: int = len(NODE_NAMES)
NODE_INDEX: dict[str, int] = {name: i for i, name in enumerate(NODE_NAMES)}

# Set of static parameters whose variation enables their outgoing edges.
VARIABLE_PARAMETERS: tuple[str, ...] = ("m", "c", "k", "x_0", "v_0")

# Conditional edges. Each entry is (source, target, gating_parameters).
# The edge is kept if any gating parameter is in the varied set.
_CONDITIONAL_EDGES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("m",   "a_0",  ("m",)),
    ("m",   "a_n",  ("m",)),
    ("c",   "cv_0", ("c",)),
    ("c",   "cv_n", ("c",)),
    ("k",   "kx_0", ("k",)),
    ("k",   "kx_n", ("k",)),
    ("x_0", "kx_0", ("x_0",)),
    ("x_0", "x_n",  ("x_0",)),
    ("v_0", "cv_0", ("v_0",)),
    ("v_0", "x_n",  ("v_0",)),
    ("v_0", "v_n",  ("v_0",)),
    ("kx_0", "a_0", ("k", "x_0")),
    ("cv_0", "a_0", ("c", "v_0")),
)

# Dynamic-evolution edges - always present.
_ALWAYS_EDGES: tuple[tuple[str, str], ...] = (
    ("a_0",  "x_n"),
    ("a_0",  "v_n"),
    ("x_n",  "kx_n"),
    ("v_n",  "cv_n"),
    ("kx_n", "a_n"),
    ("cv_n", "a_n"),
)


def all_varying_subsets() -> list[frozenset[str]]:
    """All 31 (= 2**5 - 1) non-empty subsets of {m, c, k, x_0, v_0}."""
    out: list[frozenset[str]] = []
    for r in range(1, len(VARIABLE_PARAMETERS) + 1):
        for combo in combinations(VARIABLE_PARAMETERS, r):
            out.append(frozenset(combo))
    return out


def build_ground_truth(varied: Iterable[str]) -> np.ndarray:
    """Return the 13x13 binary adjacency for the given varied-parameter set.

    Edge ``A[i, j] = 1`` means node *i* is a direct cause of node *j*.
    """
    varied_set = frozenset(varied)
    unknown = varied_set - set(VARIABLE_PARAMETERS)
    if unknown:
        raise ValueError(
            f"Unknown varied parameter(s) {sorted(unknown)}. "
            f"Valid: {VARIABLE_PARAMETERS}"
        )
    if not varied_set:
        raise ValueError("varied set must be non-empty.")

    adj = np.zeros((N_NODES, N_NODES), dtype=int)

    for src, dst, gating in _CONDITIONAL_EDGES:
        if any(g in varied_set for g in gating):
            adj[NODE_INDEX[src], NODE_INDEX[dst]] = 1

    for src, dst in _ALWAYS_EDGES:
        adj[NODE_INDEX[src], NODE_INDEX[dst]] = 1

    return adj


def transitive_closure(adj: np.ndarray) -> np.ndarray:
    """Boolean transitive closure of *adj* (excluding the identity).

    Uses iterated boolean matrix multiplication.
    """
    bool_adj = (adj != 0).astype(bool)
    closure = bool_adj.copy()
    while True:
        next_closure = closure | (closure @ bool_adj)
        if np.array_equal(next_closure, closure):
            break
        closure = next_closure
    np.fill_diagonal(closure, False)
    return closure.astype(int)


def build_reasonable_edges(adj: np.ndarray) -> np.ndarray:
    """Reasonable-edges set = transitive closure of *adj* minus *adj* itself.

    These are paths of length >= 2 in the ground-truth DAG; they encode
    physically reasonable but non-direct causal influence (e.g. ``c`` causes
    ``a_0`` indirectly through ``cv_0``, hence ``c -> a_0`` is "reasonable"
    but not a direct GT edge).
    """
    closure = transitive_closure(adj)
    return ((closure != 0) & (adj == 0)).astype(int)


def case_label(varied: Iterable[str]) -> str:
    """Canonical short label for a varied-parameter set, used in filenames.

    Order matches the legacy convention: x0, v0, m, c, k.
    """
    order = ("x_0", "v_0", "m", "c", "k")
    suffix_map = {"x_0": "x0", "v_0": "v0", "m": "m", "c": "c", "k": "k"}
    varied_set = set(varied)
    parts = [f"varying_{suffix_map[p]}" for p in order if p in varied_set]
    return "_".join(parts) if parts else "no_varying"


def case_filename_stem(varied: Iterable[str], samples: int) -> str:
    """Stem used for case CSV filenames.

    Format: ``samples=<N>[_<case_label>]``. The optional underscore is omitted
    when the varied set is empty (legacy convention).
    """
    label = case_label(varied)
    if label == "no_varying":
        return f"samples={samples}"
    return f"samples={samples}_{label}"


def save_adjacency_csv(
    adj: np.ndarray, path: str | os.PathLike[str], *, with_index: bool = False
) -> None:
    """Persist a 13x13 adjacency to disk.

    The legacy ``GROUND_TRUTH.csv`` format has no header / index, just raw
    integer entries separated by commas. We write it the same way so the
    legacy ``codes/`` plotting code can also consume our outputs if needed.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if with_index:
        np.savetxt(
            target,
            adj.astype(int),
            fmt="%d",
            delimiter=",",
            header=",".join(NODE_NAMES),
            comments="",
        )
    else:
        np.savetxt(target, adj.astype(int), fmt="%d", delimiter=",")
