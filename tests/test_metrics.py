"""Hand-computed sanity tests for the supervised + unsupervised metrics."""

from __future__ import annotations

import numpy as np
import pytest

from causal_smd.metrics_supervised import (
    compute_supervised_metrics,
    edge_orientation_breakdown,
)
from causal_smd.metrics_unsupervised import compute_unsupervised_metrics


def _toy_gt():
    # A: 0 -> 1, 1 -> 2, 2 -> 3 (chain of 4 nodes; 3 edges)
    gt = np.zeros((4, 4), dtype=int)
    gt[0, 1] = 1
    gt[1, 2] = 1
    gt[2, 3] = 1
    return gt


def test_perfect_recovery():
    gt = _toy_gt()
    pred = gt.astype(float)
    m = compute_supervised_metrics(pred, gt, threshold=0.5)
    assert m["F1"] == pytest.approx(1.0)
    assert m["TPR"] == pytest.approx(1.0)
    assert m["FDR"] == 0.0
    assert m["SHD"] == 0.0
    assert m["F1_undirected"] == pytest.approx(1.0)


def test_one_missing_edge():
    gt = _toy_gt()
    pred = gt.astype(float).copy()
    pred[2, 3] = 0  # remove last edge
    m = compute_supervised_metrics(pred, gt, threshold=0.5)
    assert m["TPR"] == pytest.approx(2 / 3)
    assert m["FDR"] == 0.0
    assert m["F1"] == pytest.approx(2 * (1.0 * 2 / 3) / (1.0 + 2 / 3))


def test_completely_wrong():
    gt = _toy_gt()
    pred = np.zeros_like(gt, dtype=float)
    pred[3, 0] = 1.0
    m = compute_supervised_metrics(pred, gt, threshold=0.5)
    assert m["TPR"] == 0.0
    assert m["FDR"] == 1.0
    assert m["F1"] == 0.0


def test_undirected_treats_swapped_orientation_as_correct():
    gt = _toy_gt()
    pred = np.zeros_like(gt, dtype=float)
    pred[1, 0] = 1.0  # reversed first edge
    pred[1, 2] = 1.0
    pred[2, 3] = 1.0
    m = compute_supervised_metrics(pred, gt, threshold=0.5)
    assert m["F1_undirected"] == pytest.approx(1.0)
    assert m["F1"] < 1.0  # but directed metric punishes the reversal


def test_reasonable_edges_relax_metric():
    gt = _toy_gt()
    re = np.zeros_like(gt)
    re[0, 2] = 1  # GT+RE has the shortcut edge
    pred = gt.astype(float).copy()
    pred[0, 2] = 1.0  # algorithm finds the shortcut
    m = compute_supervised_metrics(pred, gt, re, threshold=0.5)
    assert m["FDR"] > 0.0
    assert m["FDR_RE"] == 0.0  # under GT+RE, the shortcut is not a false positive


def test_orientation_breakdown_counts_only_detected_edges():
    gt = _toy_gt()
    pred = np.zeros_like(gt, dtype=float)
    pred[0, 1] = 1.0  # correct
    pred[2, 1] = 1.0  # reversed (1->2 in GT)
    info = edge_orientation_breakdown(pred, gt, threshold=0.5)
    assert info["edges_correctly_oriented"] == 1.0
    assert info["edges_incorrectly_oriented"] == 1.0
    assert info["orientation_accuracy"] == pytest.approx(0.5)


def test_unsupervised_metrics_sparsity_and_rank():
    adj = np.zeros((4, 4))
    metrics = compute_unsupervised_metrics(adj, threshold=0.5)
    assert metrics["sparsity"] == pytest.approx(1.0)
    assert metrics["adjacency_rank"] == pytest.approx(0.0)
    assert metrics["avg_path_length"] == pytest.approx(0.0)


def test_unsupervised_metrics_chain():
    # 4-node chain has rank 3 (3 nonzero rows, full row rank), 3 edges over 16 cells
    adj = np.zeros((4, 4))
    adj[0, 1] = adj[1, 2] = adj[2, 3] = 1
    metrics = compute_unsupervised_metrics(adj, threshold=0.5)
    assert metrics["sparsity"] == pytest.approx(1.0 - 3.0 / 16.0)
    assert metrics["adjacency_rank"] == pytest.approx(3 / 4)
    # 0->1, 0->2, 0->3, 1->2, 1->3, 2->3 in shortest paths -> 6 paths, lengths 1,2,3,1,2,1
    assert metrics["avg_path_length"] == pytest.approx((1 + 2 + 3 + 1 + 2 + 1) / 6)
