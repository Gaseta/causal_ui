"""Causal discovery: matrix safeguards, algorithms and output artefacts (paper, Section 3.1)."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.domain.models import DiscoveryRunConfig
from src.services import discovery_service as ds
from src.services.parameter_registry import DISCOVERY_ALGORITHMS

from conftest import SEM_TRUE_SKELETON, make_sem_frame

PC_PAPER_PARAMS = {"alpha": 0.10, "stable": True, "max_k": 3, "indep_test": "fisherz"}
_EDGE = re.compile(r"^(?:\d+\.\s+)?(.+?)\s+(-->|<--|---|o->|<-o|o-o|<->)\s+(.+?)$")


def _skeleton(edges: list) -> set:
    out = set()
    for e in edges:
        m = _EDGE.match(str(e).strip())
        if m:
            out.add(frozenset({m.group(1), m.group(3)}))
    return out


def _directed(edges: list) -> set:
    out = set()
    for e in edges:
        m = _EDGE.match(str(e).strip())
        if not m:
            continue
        a, rel, b = m.groups()
        if rel == "-->":
            out.add((a, b))
        elif rel == "<--":
            out.add((b, a))
    return out


def _run(path: Path, paths, algorithm: str, params: dict) -> dict:
    return ds.run_discovery(DiscoveryRunConfig(dataset_path=path, algorithm_key=algorithm, params=params, paths=paths))


@pytest.fixture(scope="module")
def pytetrad_available() -> bool:
    try:
        cls = ds._load_tetrad_search_class()
        cls(pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [1.0, 0.0, 2.0]}))
        return True
    except Exception:
        return False


# ----------------------------------------------------------------------
# Numerical safeguards applied before discovery
# ----------------------------------------------------------------------

def test_identifier_columns_are_excluded_from_the_matrix():
    df = pd.DataFrame({"PATIENT_ID": ["p1", "p2", "p3"], "SAMPLE_ID": ["s1", "s2", "s3"], "X": [1.0, 2.0, 3.0], "Y": [3.0, 1.0, 2.0]})
    _, cols, debug = ds._prepare_numeric_matrix(df)
    assert cols == ["X", "Y"]
    assert set(debug["dropped_id_columns"]) == {"PATIENT_ID", "SAMPLE_ID"}


def test_categorical_variables_are_detected_and_label_encoded():
    df = pd.DataFrame({"MENOPAUSE": ["Pre", "Post", "Post", "Pre", "Post"], "AGE": [40.0, 61.0, 70.0, 38.0, 55.0]})
    matrix, cols, debug = ds._prepare_numeric_matrix(df)
    assert debug["categorical_encoded"] == ["MENOPAUSE"]
    assert set(np.unique(matrix[:, cols.index("MENOPAUSE")])) == {0.0, 1.0}


def test_missing_values_use_zero_for_pathways_and_median_for_clinical():
    df = pd.DataFrame(
        {
            "Signal Transduction -- Signaling by WNT": [0, 2, np.nan, 1, 0],  # pathway by name
            "Immune System": [0, 1, 3, np.nan, 2],                           # pathway by integer shape
            "AGE": [40.5, np.nan, 60.5, 50.5, 70.5],                          # clinical
        }
    )
    matrix, cols, _ = ds._prepare_numeric_matrix(df)
    out = pd.DataFrame(matrix, columns=cols)
    assert out.loc[2, "Signal Transduction -- Signaling by WNT"] == 0.0
    assert out.loc[3, "Immune System"] == 0.0
    assert out.loc[1, "AGE"] == pytest.approx(55.5)


def test_zero_variance_columns_receive_a_small_perturbation():
    df = pd.DataFrame({"CONST": [5.0] * 50, "X": np.arange(50, dtype=float)})
    matrix, cols, debug = ds._prepare_numeric_matrix(df)
    assert debug["zero_variance_cols"] == ["CONST"]
    col = matrix[:, cols.index("CONST")]
    assert col.std() > 0
    assert np.allclose(col, 5.0, atol=1e-4)


def test_exactly_duplicated_feature_is_removed():
    frame = make_sem_frame(200)
    frame["A_copy"] = frame["A"]
    _, cols, debug = ds._prepare_numeric_matrix(frame)
    assert "A_copy" not in cols and "A" in cols
    assert debug["collinearity"]["duplicates_removed"] == ["A_copy"]


def test_linear_combination_is_removed_by_rank_check():
    frame = make_sem_frame(200)
    frame["A_plus_D"] = frame["A"] + frame["D"]
    _, cols, debug = ds._prepare_numeric_matrix(frame)
    assert len(debug["collinearity"]["rank_deficient_removed"]) == 1
    assert np.linalg.matrix_rank(frame[cols].to_numpy() - frame[cols].to_numpy().mean(0)) == len(cols)


# ----------------------------------------------------------------------
# Edge parsing / serialisation
# ----------------------------------------------------------------------

def test_tetrad_edge_strings_are_parsed_and_normalised():
    parsed = ds._parse_tetrad_edges(["A --> B", "C <-- B", "B --- D", "A --> B", "E o-> F", "X --> X"])
    assert parsed == [("A", "-->", "B"), ("B", "-->", "C"), ("B", "---", "D"), ("E", "o->", "F")]


def test_dot_output_preserves_edge_types():
    dot = ds._dot_from_tetrad_edges([("A", "-->", "B"), ("B", "---", "C"), ("C", "o->", "D"), ("D", "o-o", "E")])
    assert '"A" -> "B";' in dot
    assert '"B" -> "C" [dir=none];' in dot
    assert "arrowtail=odot, arrowhead=normal" in dot
    assert "arrowtail=odot, arrowhead=odot" in dot


# ----------------------------------------------------------------------
# End-to-end discovery on a known structure
# ----------------------------------------------------------------------

@pytest.mark.slow
def test_pc_recovers_true_skeleton_and_collider(sem_dataset_path, runtime_paths):
    result = _run(sem_dataset_path, runtime_paths, "pc", PC_PAPER_PARAMS)
    assert result["engine_used"] in {"py-tetrad", "causal-learn"}
    assert _skeleton(result["edges"]) == SEM_TRUE_SKELETON
    # B -> E <- D is a v-structure and must be oriented; A–B and B–C are not orientable.
    assert {("B", "E"), ("D", "E")} <= _directed(result["edges"])
    assert result["columns"] == ["A", "B", "C", "D", "E"]


@pytest.mark.slow
def test_pc_writes_all_documented_artefacts(sem_dataset_path, runtime_paths):
    result = _run(sem_dataset_path, runtime_paths, "pc", PC_PAPER_PARAMS)
    out_dir = Path(result["output_dir"])
    for name in ["pc_edges.txt", "pc.dot", "columns_used.txt", "prep_debug.json", "run_debug.json", "run_config.json"]:
        assert (out_dir / name).exists(), name
    assert json.loads((out_dir / "run_config.json").read_text()) == PC_PAPER_PARAMS
    if shutil.which("dot"):
        assert result["image_path"] is not None and Path(result["image_path"]).exists()


@pytest.mark.slow
def test_collinearity_defence_lets_pc_run_on_redundant_features(tmp_path, runtime_paths):
    frame = make_sem_frame()
    frame["B_copy"] = frame["B"]
    path = tmp_path / "redundant.tsv"
    frame.to_csv(path, sep="\t", index=False)
    result = _run(path, runtime_paths, "pc", PC_PAPER_PARAMS)
    assert "B_copy" not in result["columns"]
    assert _skeleton(result["edges"]) == SEM_TRUE_SKELETON


@pytest.mark.slow
def test_ges_recovers_true_skeleton(sem_dataset_path, runtime_paths):
    result = _run(sem_dataset_path, runtime_paths, "ges", {})
    assert result["engine_used"] == "causal-learn"
    assert _skeleton(result["edges"]) == SEM_TRUE_SKELETON


@pytest.mark.slow
def test_fges_produces_a_graph(sem_dataset_path, runtime_paths):
    result = _run(sem_dataset_path, runtime_paths, "fges", {"score": "sem_bic", "penalty_discount": 2.0})
    assert _skeleton(result["edges"]) == SEM_TRUE_SKELETON


@pytest.mark.slow
@pytest.mark.parametrize("test_name", ["chisq", "gsq"])
def test_pc_with_discrete_tests_on_tertile_discretised_data(tmp_path, runtime_paths, test_name):
    frame = make_sem_frame(3000).drop(columns="PATIENT_ID")
    discrete = frame.apply(lambda s: pd.qcut(s, 3, labels=False))
    path = tmp_path / "discrete.tsv"
    discrete.to_csv(path, sep="\t", index=False)
    result = _run(path, runtime_paths, "pc", {**PC_PAPER_PARAMS, "indep_test": test_name})
    # Discretisation loses information, so only the strongest adjacencies are required.
    assert {frozenset({"A", "B"}), frozenset({"B", "C"})} <= _skeleton(result["edges"])


# ----------------------------------------------------------------------
# FCI names and FGES on py-tetrad
# ----------------------------------------------------------------------

@pytest.mark.slow
def test_fci_output_uses_dataset_column_names(sem_dataset_path, runtime_paths):
    result = _run(sem_dataset_path, runtime_paths, "fci", {"alpha": 0.10, "indep_test": "fisherz"})
    assert _skeleton(result["edges"]) == SEM_TRUE_SKELETON
    assert {"o->", "o-o"} & {e.split()[1] for e in result["edges"]}


@pytest.mark.slow
def test_fges_runs_on_pytetrad_when_available(sem_dataset_path, runtime_paths, pytetrad_available):
    if not pytetrad_available:
        pytest.skip("py-tetrad / JVM not available")
    result = _run(sem_dataset_path, runtime_paths, "fges", {"score": "sem_bic", "penalty_discount": 2.0})
    run_debug = json.loads(Path(result["run_debug_path"]).read_text())
    assert result["engine_used"] == "py-tetrad"
    assert run_debug["fallback_used"] is False
    assert run_debug["py_tetrad"]["applied_params"] == {"score": "sem_bic", "penalty_discount": 2.0}


def test_unknown_pytetrad_score_is_returned_to_generic_params():
    class _Search:
        pass

    remaining, applied = ds._apply_pytetrad_score(_Search(), {"score": "bdeu", "penalty_discount": 2.0})
    assert applied is None
    assert remaining == {"score": "bdeu", "penalty_discount": 2.0}


# ----------------------------------------------------------------------
# Registry consistency
# ----------------------------------------------------------------------

def test_registry_backends_match_service_dispatch_table():
    for spec in DISCOVERY_ALGORITHMS:
        assert ds.ALGORITHM_BACKENDS[spec.key] == spec.backend, spec.key


def test_pc_exposes_the_tests_described_in_the_paper():
    pc = next(s for s in DISCOVERY_ALGORITHMS if s.key == "pc")
    params = {p.key: p for p in pc.parameters}
    assert {"alpha", "stable", "max_k", "indep_test"} <= set(params)
    assert {"fisherz", "chisq", "gsq"} <= set(params["indep_test"].options)
