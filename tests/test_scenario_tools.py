"""Sanity checks for the graph-comparison helper used by the scenario instructions."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent / "scenarios"))
import compare_graphs as cg  # noqa: E402


def test_metrics_on_hand_computed_example(tmp_path):
    ours = tmp_path / "ours.txt"
    ours.write_text("1. A --> B\n2. B --- C\n3. C --> D\n4. E --> F\n")
    ref = tmp_path / "ref.dot"
    ref.write_text('digraph G {\n  "B" -> "A";\n  "B" -> "C" [dir=none];\n  "C" -> "D";\n  "G" -> "H";\n}\n')
    r = cg.compare(cg.load_edges(ours), cg.load_edges(ref))
    assert (r["edges_ours"], r["edges_reference"], r["shared"]) == (4, 4, 3)
    assert r["precision"] == pytest.approx(0.75)
    assert r["recall"] == pytest.approx(0.75)
    assert r["jaccard"] == pytest.approx(3 / 5)
    # A->B vs B->A disagree; B---C and C->D agree.
    assert r["same_orientation"] == 2


def test_pytetrad_dot_undirected_edges_are_read_as_undirected(tmp_path):
    path = tmp_path / "pc.dot"
    path.write_text('digraph g {\n "A" -> "B" [arrowtail=none, arrowhead=none];\n "B" -> "C" [arrowtail=none, arrowhead=normal];\n}\n')
    edges = cg.load_edges(path)
    assert edges[frozenset({"A", "B"})][1] == "---"
    assert cg.parents(edges, "C") == ["B"]
    assert cg.adjacent(edges, "B") == ["A", "C"]


def test_rename_aligns_node_labels(tmp_path):
    path = tmp_path / "e.txt"
    path.write_text("SPY --> Smoking\n")
    edges = cg.load_edges(path, rename={"SPY": "SMOKING_PACK_YEARS"})
    assert frozenset({"SMOKING_PACK_YEARS", "Smoking"}) in edges
