"""Every discovery algorithm listed in the paper (PC, FGES, FCI), with each independence test,
on each engine, and the hand-off of its graph to the inference module."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

from src.domain.models import DiscoveryRunConfig
from src.services import discovery_service as ds
from src.services import inference_service as inf

from conftest import SEM_TRUE_SKELETON, make_sem_frame

COLUMNS = {"A", "B", "C", "D", "E"}


@pytest.fixture(scope="module")
def datasets(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("algos")
    continuous = root / "continuous.tsv"
    make_sem_frame(1000).to_csv(continuous, sep="\t", index=False)
    discrete = root / "discrete.tsv"
    frame = make_sem_frame(3000).set_index("PATIENT_ID")
    frame.apply(lambda s: pd.qcut(s, 3, labels=False)).reset_index().to_csv(discrete, sep="\t", index=False)
    return {"continuous": continuous, "discrete": discrete}


@pytest.fixture(params=["py-tetrad", "causal-learn"])
def engine(request, monkeypatch):
    """Runs each test once with py-tetrad allowed and once with py-tetrad unavailable."""
    if request.param == "causal-learn":
        def unavailable():
            raise RuntimeError("py-tetrad disabled for this test")
        monkeypatch.setattr(ds, "_load_tetrad_search_class", unavailable)
    else:
        try:
            ds._load_tetrad_search_class()(pd.DataFrame({"a": [0.0, 1.0], "b": [1.0, 0.0]}))
        except Exception:
            pytest.skip("py-tetrad / JVM not available")
    return request.param


def _discover(path: Path, paths, algorithm: str, params: dict) -> dict:
    return ds.run_discovery(DiscoveryRunConfig(dataset_path=path, algorithm_key=algorithm, params=params, paths=paths))


def _skeleton_from_dot(dot_path: Path) -> set:
    return {frozenset(p) for p in re.findall(r'"(.*?)"\s*->\s*"(.*?)"', Path(dot_path).read_text())}


CASES = [
    pytest.param("pc", {"alpha": 0.10, "stable": True, "max_k": 3, "indep_test": "fisherz"}, "continuous", id="pc-fisherz"),
    pytest.param("pc", {"alpha": 0.10, "stable": True, "max_k": 3, "indep_test": "chisq"}, "discrete", id="pc-chisq"),
    pytest.param("pc", {"alpha": 0.10, "stable": True, "max_k": 3, "indep_test": "gsq"}, "discrete", id="pc-gsq"),
    pytest.param("fges", {"score": "sem_bic", "penalty_discount": 2.0}, "continuous", id="fges"),
    pytest.param("fci", {"alpha": 0.10, "indep_test": "fisherz"}, "continuous", id="fci-fisherz"),
    pytest.param("fci", {"alpha": 0.10, "indep_test": "chisq"}, "discrete", id="fci-chisq"),
    pytest.param("fci", {"alpha": 0.10, "indep_test": "gsq"}, "discrete", id="fci-gsq"),
]


@pytest.mark.slow
@pytest.mark.parametrize("algorithm, params, data", CASES)
def test_algorithm_runs_and_recovers_the_true_skeleton(algorithm, params, data, datasets, runtime_paths, engine):
    result = _discover(datasets[data], runtime_paths, algorithm, params)
    assert result["edges"], "no edges returned"
    skeleton = _skeleton_from_dot(result["dot_path"])
    assert set().union(*skeleton) <= COLUMNS
    if data == "discrete":
        # Tertile discretisation loses information; the two strongest adjacencies must remain.
        assert {frozenset({"A", "B"}), frozenset({"B", "C"})} <= skeleton
    else:
        assert skeleton == SEM_TRUE_SKELETON


@pytest.mark.slow
def test_pc_hand_off_keeps_every_adjacency_on_pytetrad(datasets, runtime_paths):
    """With py-tetrad, undirected CPDAG edges reach inference oriented in PC's output order."""
    try:
        ds._load_tetrad_search_class()(pd.DataFrame({"a": [0.0, 1.0], "b": [1.0, 0.0]}))
    except Exception:
        pytest.skip("py-tetrad / JVM not available")
    result = _discover(datasets["continuous"], runtime_paths, "pc", {"alpha": 0.10, "stable": True, "max_k": 3, "indep_test": "fisherz"})
    graph, _, debug = inf._graph_to_dot(Path(result["dot_path"]))
    assert result["engine_used"] == "py-tetrad"
    assert debug["undirected_dropped"] == 0
    assert {frozenset(e) for e in graph.edges()} == SEM_TRUE_SKELETON
