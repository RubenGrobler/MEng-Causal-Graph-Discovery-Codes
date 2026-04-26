"""Tests for the 13-node SCM and pruning rules in ``causal_smd.ground_truth``."""

from __future__ import annotations

import numpy as np
import pytest

from causal_smd.ground_truth import (
    NODE_INDEX,
    NODE_NAMES,
    VARIABLE_PARAMETERS,
    all_varying_subsets,
    build_ground_truth,
    build_reasonable_edges,
    case_filename_stem,
    case_label,
    transitive_closure,
)


def _has_edge(adj: np.ndarray, src: str, dst: str) -> bool:
    return adj[NODE_INDEX[src], NODE_INDEX[dst]] == 1


def test_31_subsets_enumerated():
    subsets = all_varying_subsets()
    assert len(subsets) == 31  # 2**5 - 1
    assert frozenset(VARIABLE_PARAMETERS) in subsets
    assert frozenset({"m"}) in subsets


def test_full_case_matches_thesis_scm():
    adj = build_ground_truth(VARIABLE_PARAMETERS)
    expected = [
        ("m", "a_0"), ("m", "a_n"),
        ("c", "cv_0"), ("c", "cv_n"),
        ("k", "kx_0"), ("k", "kx_n"),
        ("x_0", "kx_0"), ("x_0", "x_n"),
        ("v_0", "cv_0"), ("v_0", "x_n"), ("v_0", "v_n"),
        ("kx_0", "a_0"),
        ("cv_0", "a_0"),
        ("a_0", "x_n"), ("a_0", "v_n"),
        ("x_n", "kx_n"), ("v_n", "cv_n"),
        ("kx_n", "a_n"), ("cv_n", "a_n"),
    ]
    for src, dst in expected:
        assert _has_edge(adj, src, dst), f"Missing edge {src} -> {dst}"
    assert adj.sum() == len(expected)


def test_pruning_removes_outgoing_edges_for_constant_parameters():
    # Only m varies: c, k, x_0, v_0 fixed -> all their outgoing edges removed
    adj = build_ground_truth({"m"})
    for fixed in ("c", "k", "x_0", "v_0"):
        row = adj[NODE_INDEX[fixed], :]
        assert row.sum() == 0, f"{fixed} should have no outgoing edges when not varying"
    # m's edges are kept
    assert _has_edge(adj, "m", "a_0")
    assert _has_edge(adj, "m", "a_n")


def test_dynamic_evolution_edges_always_present():
    for varied in (frozenset({"m"}), frozenset({"c"}), frozenset({"v_0"})):
        adj = build_ground_truth(varied)
        for src, dst in [
            ("a_0", "x_n"), ("a_0", "v_n"),
            ("x_n", "kx_n"), ("v_n", "cv_n"),
            ("kx_n", "a_n"), ("cv_n", "a_n"),
        ]:
            assert _has_edge(adj, src, dst), f"{src}->{dst} missing for varied={set(varied)}"


def test_intermediate_edges_gated_correctly():
    # kx_0 -> a_0 should be present whenever k OR x_0 varies
    assert _has_edge(build_ground_truth({"k"}), "kx_0", "a_0")
    assert _has_edge(build_ground_truth({"x_0"}), "kx_0", "a_0")
    assert not _has_edge(build_ground_truth({"v_0"}), "kx_0", "a_0")
    # cv_0 -> a_0 should be present whenever c OR v_0 varies
    assert _has_edge(build_ground_truth({"c"}), "cv_0", "a_0")
    assert _has_edge(build_ground_truth({"v_0"}), "cv_0", "a_0")
    assert not _has_edge(build_ground_truth({"x_0"}), "cv_0", "a_0")


def test_reasonable_edges_are_disjoint_from_ground_truth():
    for varied in all_varying_subsets():
        gt = build_ground_truth(varied)
        re = build_reasonable_edges(gt)
        overlap = (gt != 0) & (re != 0)
        assert not overlap.any(), f"GT and RE overlap for varied={set(varied)}"


def test_reasonable_edges_match_transitive_closure_minus_gt():
    for varied in (frozenset({"m"}), frozenset({"k", "x_0"}), VARIABLE_PARAMETERS):
        gt = build_ground_truth(varied)
        closure = transitive_closure(gt)
        expected = ((closure != 0) & (gt == 0)).astype(int)
        assert np.array_equal(build_reasonable_edges(gt), expected)


def test_case_label_canonical_order():
    assert case_label({"k", "m"}) == "varying_m_varying_k"
    assert case_label({"v_0", "x_0"}) == "varying_x0_varying_v0"
    assert case_label(VARIABLE_PARAMETERS) == "varying_x0_varying_v0_varying_m_varying_c_varying_k"


def test_case_filename_stem():
    assert case_filename_stem({"m"}, 1000) == "samples=1000_varying_m"


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        build_ground_truth([])
    with pytest.raises(ValueError):
        build_ground_truth({"unknown"})
