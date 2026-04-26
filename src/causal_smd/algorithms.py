"""Unified wrappers around the twelve causal graph discovery algorithms
compared in the thesis (Methodology Table tab: models).

Static algorithms (operate on i.i.d. row-wise feature data):
    PC, LiNGAM, DirectLiNGAM, NOTEARS, NOTEARSMLP, GraNDAG, GOLEM, GAE, MCSL

Dynamic algorithms (operate on time-series data):
    PCMCI, VARLiNGAM, DYNOTEARS

Each wrapper accepts a ``pandas.DataFrame`` (rows = samples, cols = features)
and returns an integer adjacency matrix indexed by the *physical* node names
(post-aggregation for static algorithms; lag1+lag0 stacked for dynamic).
"""

from __future__ import annotations

import math
import warnings
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import erfc as _sp_erfc

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


_SQRT2 = math.sqrt(2.0)


# ============================================================================
# FastPC: vectorised Fisher-Z PC algorithm (depth-0 vectorised, neighbour sets)
# Reproduces the exact behaviour of the legacy codes/analysis_common.py FastPC.
# ============================================================================


def _fisherz_pvalue(r: float, n: int, k: int) -> float:
    r = min(0.99999, max(-0.99999, r))
    stat = math.sqrt(max(n - k - 3, 1)) * 0.5 * math.log1p(2.0 * r / (1.0 - r))
    return _sp_erfc(abs(stat) / _SQRT2)


class FastPC:
    """Fast PC implementation: vectorised depth-0, neighbour-set higher depths."""

    def __init__(
        self, alpha: float = 0.05, variant: str = "stable", priori_knowledge=None
    ) -> None:
        self.alpha = alpha
        self.variant = variant
        self.priori_knowledge = priori_knowledge
        self.causal_matrix: np.ndarray | None = None

    def learn(self, data: pd.DataFrame | np.ndarray, **_kwargs: Any) -> None:
        from castle.algorithms.pc.pc import orient

        X = data.to_numpy() if isinstance(data, pd.DataFrame) else np.asarray(data, dtype=float)
        skeleton, sep_set = self._skeleton(X)
        self.causal_matrix = orient(skeleton, sep_set, self.priori_knowledge).astype(int)

    def _skeleton(self, X: np.ndarray):
        n, p = X.shape
        corr = np.corrcoef(X.T)
        nodes = list(range(p))

        r = np.clip(corr, -0.99999, 0.99999)
        z_stats = math.sqrt(max(n - 3, 1)) * 0.5 * np.log1p(2.0 * r / (1.0 - r))
        p_mat = _sp_erfc(np.abs(z_stats) / _SQRT2)
        skeleton = (p_mat < self.alpha).astype(float)
        np.fill_diagonal(skeleton, 0.0)
        sep_set: dict = {(i, j): [] for i, j in combinations(nodes, 2) if skeleton[i, j] == 0}

        def _nbrs(sk, node):
            return set(np.nonzero(sk[node])[0])

        def _partial_r(i, j, z_list):
            k = len(z_list)
            if k == 0:
                return corr[i, j]
            idx = [i, j] + z_list
            sub = corr[np.ix_(idx, idx)]
            try:
                pm = np.linalg.inv(sub)
            except np.linalg.LinAlgError:
                pm = np.linalg.pinv(sub)
            return -pm[0, 1] / math.sqrt(abs(pm[0, 0] * pm[1, 1]))

        d = 0
        while True:
            pairs = [(i, j) for i, j in combinations(nodes, 2) if skeleton[i, j]]
            if not any(len(_nbrs(skeleton, i) - {j}) > d for i, j in pairs):
                break
            d += 1
            if self.variant == "stable":
                skel_snap = skeleton.copy()

            for i, j in combinations(nodes, 2):
                if not skeleton[i, j]:
                    continue
                ref = skel_snap if self.variant == "stable" else skeleton
                z_cands = list(_nbrs(ref, i) - {j})
                if len(z_cands) < d:
                    continue
                for z_tuple in combinations(z_cands, d):
                    z_list = list(z_tuple)
                    r_val = _partial_r(i, j, z_list)
                    if _fisherz_pvalue(r_val, n, d) >= self.alpha:
                        skeleton[i, j] = skeleton[j, i] = 0.0
                        sep_set[(i, j)] = z_list
                        break

        return skeleton, sep_set


# ============================================================================
# Static feature aggregation for vector-valued representations
# ============================================================================

_FEATURE_SUFFIXES_TO_STRIP = ("_rms", "_freq", "_logdec", "_kurt", "_sc", "_env")


def _infer_node_groups(columns: list[str]) -> tuple[list[str], list[str]]:
    """Map column names to group names by stripping known feature suffixes."""
    group_names: list[str] = []
    column_to_group: list[str] = []
    seen: set[str] = set()
    for col in columns:
        if col.endswith(_FEATURE_SUFFIXES_TO_STRIP):
            group = col.rsplit("_", 1)[0]
        else:
            group = col
        column_to_group.append(group)
        if group not in seen:
            seen.add(group)
            group_names.append(group)
    return group_names, column_to_group


def aggregate_adjacency(
    causal_matrix: np.ndarray, columns: list[str]
) -> tuple[np.ndarray, list[str]]:
    """Collapse the per-feature NxN adjacency to per-physical-node GxG.

    Vector-valued response features (e.g. ``x_n_rms``, ``x_n_kurt``) are merged
    back to their parent node (``x_n``) by taking the maximum-magnitude entry
    over the (source-group, target-group) block. Within-group cross-feature
    edges (e.g. ``x_n_rms -> x_n_kurt``) are dropped because they have no
    valid physical interpretation as a self-loop.
    """
    group_names, column_to_group = _infer_node_groups(columns)
    if len(group_names) == len(columns):
        return causal_matrix, columns

    n_groups = len(group_names)
    group_to_idx = {name: i for i, name in enumerate(group_names)}
    col_group_idx = [group_to_idx[g] for g in column_to_group]

    result = np.zeros((n_groups, n_groups))
    for i in range(causal_matrix.shape[0]):
        for j in range(causal_matrix.shape[1]):
            gi, gj = col_group_idx[i], col_group_idx[j]
            if gi == gj and i != j:
                continue
            if abs(causal_matrix[i, j]) > abs(result[gi, gj]):
                result[gi, gj] = causal_matrix[i, j]
    return result, group_names


# ============================================================================
# Static algorithm dispatch
# ============================================================================

STATIC_ALGORITHMS: tuple[str, ...] = (
    "PC",
    "LiNGAM",
    "DirectLiNGAM",
    "NOTEARS",
    "NOTEARSMLP",
    "GraNDAG",
    "GOLEM",
    "GAE",
    "MCSL",
)

DYNAMIC_ALGORITHMS: tuple[str, ...] = ("PCMCI", "VARLiNGAM", "DYNOTEARS")


def _device() -> str:
    try:
        import torch

        return "gpu" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _get_static_class(name: str):
    """Lazy import of gCastle classes to avoid heavy import at module load."""
    if name in {"LiNGAM", "DirectLiNGAM"}:
        from castle.algorithms import ICALiNGAM, DirectLiNGAM

        return {"LiNGAM": ICALiNGAM, "DirectLiNGAM": DirectLiNGAM}[name]
    if name == "NOTEARS":
        from castle.algorithms import Notears

        return Notears
    if name == "NOTEARSMLP":
        from castle.algorithms import NotearsNonlinear

        return NotearsNonlinear
    if name == "GraNDAG":
        from castle.algorithms import GraNDAG

        return GraNDAG
    if name == "GOLEM":
        from castle.algorithms import GOLEM

        return GOLEM
    if name == "GAE":
        from castle.algorithms import GAE

        return GAE
    if name == "MCSL":
        from castle.algorithms import MCSL

        return MCSL
    raise ValueError(f"Unknown static algorithm: {name}")


def run_static_algorithm(
    name: str,
    data: pd.DataFrame,
    *,
    params: dict[str, Any] | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, list[str]]:
    """Run a single static algorithm and return its (group-aggregated) adjacency.

    The ``threshold`` parameter is popped before construction (gCastle's LiNGAM
    classes don't accept it) and applied post-fit to binarise weighted edges.
    """
    params = dict(params or {})
    threshold = params.pop("threshold", None)
    columns = list(data.columns)
    n_vars = data.shape[1]
    device = _device()

    if name == "PC":
        algo = FastPC(**params)
    else:
        cls = _get_static_class(name)
        if name == "GraNDAG":
            batch_size = max(1, min(64, data.shape[0]))
            algo = cls(batch_size=batch_size, input_dim=n_vars, device_type=device, **params)
        elif name == "GAE":
            algo = cls(input_dim=n_vars, device_type=device, seed=seed, **params)
        elif name == "GOLEM":
            golem_kwargs: dict[str, Any] = {"device_type": device, "seed": seed}
            if "num_iter" not in params:
                golem_kwargs["num_iter"] = 10000
            algo = cls(**golem_kwargs, **params)
        elif name in {"MCSL", "NOTEARSMLP"}:
            algo = cls(device_type=device, **params)
        else:
            algo = cls(**params)

    algo.learn(data.to_numpy())
    causal = np.asarray(algo.causal_matrix, dtype=float)
    if threshold is not None:
        causal = (np.abs(causal) >= float(threshold)).astype(int)
    return aggregate_adjacency(causal, columns)


# ============================================================================
# Dynamic algorithms
# ============================================================================


def run_dynamic_algorithm(
    name: str,
    data: pd.DataFrame,
    *,
    params: dict[str, Any] | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, list[str]]:
    """Run a single dynamic algorithm and return its (lag1+lag0 stacked) adjacency."""
    params = dict(params or {})
    n_vars = data.shape[1]
    columns = list(data.columns)
    full_size = 2 * n_vars
    lag_nodes = [f"{c}_lag1" for c in columns] + [f"{c}_lag0" for c in columns]

    if name == "VARLiNGAM":
        from lingam import VARLiNGAM

        var_params = dict(params)
        num_lags = int(var_params.pop("lags", 1))
        threshold = var_params.pop("threshold", None)
        var_params.pop("random_state", None)
        model = VARLiNGAM(lags=num_lags, random_state=seed, **var_params)
        model.fit(data)

        adjacency_blocks = [
            block.T for block in model.adjacency_matrices_[: num_lags + 1]
        ]
        while len(adjacency_blocks) < 2:
            adjacency_blocks.append(np.zeros((n_vars, n_vars)))
        discovered = np.hstack(adjacency_blocks[:2])

        full = np.zeros((full_size, full_size), dtype=float)
        full[0:n_vars, :] = discovered
        full[n_vars:full_size, n_vars:full_size] = discovered[:, 0:n_vars]
        if threshold is None:
            full = (np.abs(full) > 0).astype(int)
        else:
            full = (np.abs(full) >= float(threshold)).astype(int)
        return full, lag_nodes

    if name == "DYNOTEARS":
        from causalnex.structure.dynotears import from_pandas_dynamic

        dyno_kwargs: dict[str, Any] = {"p": 1, "max_iter": 10000, "w_threshold": 0.3}
        dyno_kwargs.update(params)
        sm = from_pandas_dynamic(data, **dyno_kwargs)
        node_map = {name: idx for idx, name in enumerate(lag_nodes)}
        full = np.zeros((full_size, full_size), dtype=int)
        for from_node, to_node in sm.edges():
            if from_node in node_map and to_node in node_map:
                full[node_map[from_node], node_map[to_node]] = 1
        full[0:n_vars, 0:n_vars] = full[n_vars:full_size, n_vars:full_size]
        return full, lag_nodes

    if name == "PCMCI":
        from tigramite.data_processing import DataFrame as TigramiteDataFrame
        from tigramite.independence_tests.parcorr import ParCorr
        from tigramite.pcmci import PCMCI

        kwargs: dict[str, Any] = {"tau_max": 1, "pc_alpha": None, "alpha_level": 0.05}
        kwargs.update(params)
        td = TigramiteDataFrame(data.values, var_names=columns)
        pcmci = PCMCI(dataframe=td, cond_ind_test=ParCorr())
        results = pcmci.run_pcmci(**kwargs)
        alpha_level = float(kwargs.get("alpha_level", 0.05))
        tau_max = int(kwargs.get("tau_max", 1))
        p_matrix = results["p_matrix"]
        if p_matrix.shape[2] < tau_max + 1:
            pad = (tau_max + 1) - p_matrix.shape[2]
            p_matrix = np.pad(
                p_matrix, ((0, 0), (0, 0), (0, pad)), mode="constant", constant_values=1.0
            )
        contemporaneous = (p_matrix[:, :, 0] < alpha_level).astype(int).T
        lag_idx = 1 if p_matrix.shape[2] > 1 else 0
        lagged = (p_matrix[:, :, lag_idx] < alpha_level).astype(int).T
        sig = np.hstack([np.triu(contemporaneous), lagged])
        full = np.zeros((full_size, full_size), dtype=int)
        full[0:n_vars, :] = sig
        full[n_vars:full_size, n_vars:full_size] = sig[:, 0:n_vars]
        return full, lag_nodes

    raise ValueError(f"Unknown dynamic algorithm: {name}")


def run_algorithm(
    name: str,
    data: pd.DataFrame,
    *,
    params: dict[str, Any] | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, list[str]]:
    """Dispatch to either ``run_static_algorithm`` or ``run_dynamic_algorithm``."""
    if name in STATIC_ALGORITHMS:
        return run_static_algorithm(name, data, params=params, seed=seed)
    if name in DYNAMIC_ALGORITHMS:
        return run_dynamic_algorithm(name, data, params=params, seed=seed)
    raise ValueError(f"Unknown algorithm: {name}")
