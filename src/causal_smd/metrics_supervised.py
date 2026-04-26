"""Supervised graph-discovery metrics used in the thesis.

Implements the supervised metric set defined in the Methodology chapter
(Section "Supervised metrics"):

- ``F1``  : F1 score
- ``TPR`` : True positive rate (recall)
- ``FPR`` : False positive rate
- ``FDR`` : False discovery rate
- ``SHD`` : Structural Hamming distance, normalised by ``d * (d - 1)``

Each metric is computed in two flavours:

- *directed*  - exact entry-by-entry match (excluding the diagonal)
- *undirected* - upper-triangle of ``W | W^T`` is sufficient

When a *reasonable-edges* matrix is supplied, the reference is taken as
``GT | RE`` and the same metrics are reported with a ``_RE`` suffix in
the returned dict (matching the legacy
`codes/metrics_saver.py::compare_dags_metrics` keys, minus AUPR which the
thesis does not use).
"""

from __future__ import annotations

import numpy as np


def _binarise(adj: np.ndarray, threshold: float) -> np.ndarray:
    return (adj >= threshold).astype(int)


def _supervised_metrics_for_reference(
    pred_adj: np.ndarray, reference_dag: np.ndarray, *, undirected: bool
) -> dict[str, float]:
    d = pred_adj.shape[0]

    if undirected:
        tp = fp = fn = tn = 0
        for i in range(d):
            for j in range(i + 1, d):
                pred_edge = (pred_adj[i, j] != 0) or (pred_adj[j, i] != 0)
                ref_edge = (reference_dag[i, j] != 0) or (reference_dag[j, i] != 0)
                if pred_edge and ref_edge:
                    tp += 1
                elif pred_edge and not ref_edge:
                    fp += 1
                elif not pred_edge and ref_edge:
                    fn += 1
                else:
                    tn += 1
        shd = fp + fn
    else:
        pred_no_diag = pred_adj.copy()
        ref_no_diag = reference_dag.copy()
        np.fill_diagonal(pred_no_diag, 0)
        np.fill_diagonal(ref_no_diag, 0)
        tp = int(np.sum((pred_no_diag == 1) & (ref_no_diag == 1)))
        fp = int(np.sum((pred_no_diag == 1) & (ref_no_diag == 0)))
        fn = int(np.sum((pred_no_diag == 0) & (ref_no_diag == 1)))
        tn = int(np.sum((pred_no_diag == 0) & (ref_no_diag == 0)))
        shd = 0
        for i in range(d):
            for j in range(i + 1, d):
                p_ij, p_ji = pred_no_diag[i, j], pred_no_diag[j, i]
                r_ij, r_ji = ref_no_diag[i, j], ref_no_diag[j, i]
                if p_ij == r_ij and p_ji == r_ji:
                    continue
                if p_ij == r_ji and p_ji == r_ij:
                    shd += 1
                else:
                    shd += int(p_ij != r_ij) + int(p_ji != r_ji)

    tpr = float("nan") if (tp + fn) == 0 else tp / (tp + fn)
    fpr = float("nan") if (fp + tn) == 0 else fp / (fp + tn)
    fdr = 0.0 if (tp + fp) == 0 else fp / (tp + fp)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tpr if not np.isnan(tpr) else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    )
    shd_norm = float(shd / (d * (d - 1))) if d > 1 else 0.0

    return {"F1": f1, "TPR": tpr, "FPR": fpr, "FDR": fdr, "SHD": shd_norm}


def compute_supervised_metrics(
    discovered_adj: np.ndarray,
    ground_truth_adj: np.ndarray,
    reasonable_edges_adj: np.ndarray | None = None,
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute all supervised metrics for one (discovered, GT[, RE]) triple.

    Returned keys:
    ``F1``, ``F1_undirected``, ``TPR``, ``TPR_undirected``, ... (5 metrics × 2
    orientations = 10 keys for GT). When *reasonable_edges_adj* is provided
    the same 10 keys are also returned with a ``_RE`` suffix referring to the
    GT|RE union.
    """
    if discovered_adj.shape != ground_truth_adj.shape:
        raise ValueError(
            f"Shape mismatch: discovered {discovered_adj.shape} vs GT {ground_truth_adj.shape}"
        )
    pred = _binarise(np.asarray(discovered_adj, dtype=float), threshold)

    out: dict[str, float] = {}

    gt_ref = (np.asarray(ground_truth_adj) != 0).astype(int)
    for undirected, suffix in ((False, ""), (True, "_undirected")):
        for k, v in _supervised_metrics_for_reference(pred, gt_ref, undirected=undirected).items():
            out[f"{k}{suffix}"] = v

    if reasonable_edges_adj is not None:
        if reasonable_edges_adj.shape != ground_truth_adj.shape:
            raise ValueError("RE matrix has different shape from GT")
        re_ref = ((np.asarray(ground_truth_adj) != 0) | (np.asarray(reasonable_edges_adj) != 0)).astype(int)
        for undirected, suffix in ((False, "_RE"), (True, "_RE_undirected")):
            for k, v in _supervised_metrics_for_reference(pred, re_ref, undirected=undirected).items():
                out[f"{k}{suffix}"] = v

    return out


def edge_orientation_breakdown(
    discovered_adj: np.ndarray,
    ground_truth_adj: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Among the *correctly detected* edges (undirected), how many are correctly oriented?

    Used by the §3.1 Step 3 *edge orientation* analysis.
    """
    pred = _binarise(np.asarray(discovered_adj, dtype=float), threshold)
    gt = (np.asarray(ground_truth_adj) != 0).astype(int)
    np.fill_diagonal(pred, 0)
    np.fill_diagonal(gt, 0)
    d = pred.shape[0]
    correct = incorrect = total = 0
    for i in range(d):
        for j in range(d):
            if i == j:
                continue
            if pred[i, j] == 1:
                if gt[i, j] == 1:
                    correct += 1
                    total += 1
                elif gt[j, i] == 1:
                    incorrect += 1
                    total += 1
    ratio = correct / total if total > 0 else float("nan")
    return {
        "edges_correctly_oriented": float(correct),
        "edges_incorrectly_oriented": float(incorrect),
        "edges_oriented_total": float(total),
        "orientation_accuracy": ratio,
    }
