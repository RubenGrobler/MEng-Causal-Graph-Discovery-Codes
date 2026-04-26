"""Unsupervised graph-property metrics used in the thesis §3.2.3 study.

Per the thesis (Methodology Section "Unsupervised metrics"), the four
unsupervised metrics evaluated against F1 are:

- ``sparsity``               : ``1 - nnz(W)/d^2``
- ``node_degree_entropy``    : Shannon entropy of the node-degree distribution
- ``avg_path_length``        : mean shortest-path length over all reachable
                               directed pairs (0 when there are no paths)
- ``adjacency_rank``         : ``rank(W) / d``
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.stats import entropy as _scipy_entropy


def compute_unsupervised_metrics(
    adj: np.ndarray, *, threshold: float = 0.5
) -> dict[str, float]:
    """Compute the four unsupervised metrics on a (possibly weighted) adjacency."""
    arr = np.asarray(adj, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("adjacency must be a square 2D array")
    d = arr.shape[0]
    nnz = int(np.count_nonzero(arr))
    sparsity = 1.0 - nnz / (d * d)

    try:
        rank_norm = float(np.linalg.matrix_rank(arr) / d)
    except np.linalg.LinAlgError:
        rank_norm = 0.0 if nnz == 0 else float("nan")

    binary = (arr >= threshold).astype(int)
    G = nx.DiGraph(binary)
    degrees = [deg for _, deg in G.degree()]
    if not degrees or len(set(degrees)) <= 1:
        degree_entropy = 0.0
    else:
        _, counts = np.unique(degrees, return_counts=True)
        degree_entropy = float(_scipy_entropy(counts / d, base=2))

    try:
        all_sp = dict(nx.all_pairs_shortest_path(G))
        total_len = num_paths = 0
        for src, paths in all_sp.items():
            for tgt, path in paths.items():
                if src == tgt:
                    continue
                total_len += len(path) - 1
                num_paths += 1
        avg_path_length = total_len / num_paths if num_paths > 0 else 0.0
    except Exception:
        avg_path_length = float("nan")

    return {
        "sparsity": float(sparsity),
        "node_degree_entropy": float(degree_entropy),
        "avg_path_length": float(avg_path_length),
        "adjacency_rank": float(rank_norm),
    }
