"""Causal inference: graph hand-off, identification, estimation and refutation (paper, Section 3.1)."""

from __future__ import annotations

from pathlib import Path

import dowhy
import pandas as pd
import pytest

from src.domain.models import InferenceRunConfig
from src.services import inference_service as inf

from conftest import CONFOUNDED_TRUE_ATE, make_confounded_frame

PAPER_REFUTERS = ["placebo_treatment_refuter", "random_common_cause", "data_subset_refuter"]
FAST_REFUTER_PARAMS = {
    "placebo_treatment_refuter": {"placebo_type": "permute", "num_simulations": 15},
    "random_common_cause": {"num_simulations": 15},
    "data_subset_refuter": {"subset_fraction": 0.8, "num_simulations": 15},
}


def _dowhy_version() -> tuple:
    return tuple(int(p) for p in dowhy.__version__.split(".")[:2])


requires_modern_dowhy = pytest.mark.skipif(
    _dowhy_version() < (0, 9),
    reason="DoWhy < 0.9 does not accept a networkx graph; see test_installed_dowhy_accepts_networkx_graphs",
)


def _config(dataset: Path, graph: Path, paths, treatments, outcomes, *, method="backdoor.linear_regression",
            estimate_params=None, refuters=None, all_pairs=False) -> InferenceRunConfig:
    refuters = PAPER_REFUTERS if refuters is None else refuters
    return InferenceRunConfig(
        dataset_path=dataset,
        graph_path=graph,
        estimate_method=method,
        estimate_params=estimate_params or {},
        refuters=refuters,
        refuter_params={r: FAST_REFUTER_PARAMS.get(r, {}) for r in refuters},
        treatment_columns=treatments,
        outcome_columns=outcomes,
        all_pairs=all_pairs,
        paths=paths,
    )


@pytest.fixture
def confounded_inputs(tmp_path):
    data = tmp_path / "confounded.tsv"
    make_confounded_frame().to_csv(data, sep="\t", index=False)
    graph = tmp_path / "graph_edges.txt"
    graph.write_text("Z --> T\nZ --> Y\nT --> Y\n")
    return data, graph


def test_installed_dowhy_accepts_networkx_graphs():
    """The service passes an nx.DiGraph to CausalModel, which requires DoWhy >= 0.9.

    On older versions every pair is skipped with ``causal_model_init_failed``.
    """
    assert _dowhy_version() >= (0, 9), f"installed DoWhy {dowhy.__version__} is too old"


# ----------------------------------------------------------------------
# Graph loading (discovery -> inference hand-off)
# ----------------------------------------------------------------------

def test_tetrad_edges_are_loaded_into_a_directed_graph(tmp_path):
    path = tmp_path / "edges.txt"
    path.write_text("A --> B\nC <-- B\nPATIENT_ID --> A\n")
    graph, dot, debug = inf._graph_to_dot(path)
    assert set(graph.edges()) == {("A", "B"), ("B", "C")}
    assert debug["id_nodes_dropped"] == ["PATIENT_ID"]
    assert '"A" -> "B";' in dot


def test_dot_files_from_discovery_are_loaded(tmp_path):
    path = tmp_path / "pc.dot"
    path.write_text('digraph G {\n  rankdir=LR;\n  "A" -> "B";\n  "C" -> "B";\n}\n')
    graph, _, debug = inf._graph_to_dot(path)
    assert set(graph.edges()) == {("A", "B"), ("C", "B")}
    assert debug["input_format"] == "dot"


def test_pytetrad_dot_undirected_edges_are_oriented_in_listing_order(tmp_path):
    """py-tetrad encodes an undirected edge as ``arrowtail=none, arrowhead=none``.

    The inference loader keeps such an edge as directed from the first to the second
    node, i.e. the CPDAG is resolved into one member of its equivalence class.
    """
    path = tmp_path / "pc.dot"
    path.write_text(
        'digraph g {\n "A" -> "B" [arrowtail=none, arrowhead=none];\n'
        ' "B" -> "C" [arrowtail=none, arrowhead=normal];\n}\n'
    )
    graph, _, debug = inf._graph_to_dot(path)
    assert set(graph.edges()) == {("A", "B"), ("B", "C")}
    assert debug["undirected_dropped"] == 0


# ----------------------------------------------------------------------
# Pair generation and parameter plumbing
# ----------------------------------------------------------------------

def test_exhaustive_pairs_are_the_ordered_product_without_self_pairs():
    variables = [f"V{i}" for i in range(16)]
    pairs = list(inf._pair_iterator(variables, variables, all_pairs=True))
    assert len(pairs) == 16 * 15
    assert all(t != o for t, o in pairs)


def test_positional_pairs_zip_the_two_lists():
    assert list(inf._pair_iterator(["A", "B", "C"], ["X", "B"], all_pairs=False)) == [("A", "X")]


def test_estimator_parameters_are_split_into_direct_and_method_specific():
    direct, method = inf._split_estimate_params({"target_units": "ate", "test_significance": True, "glm_family": "binomial"})
    assert direct == {"target_units": "ate", "test_significance": True}
    assert method == {"glm_family": "binomial"}


@pytest.mark.parametrize(
    "refuter, p_value, expected",
    [
        ("placebo_treatment_refuter", 0.40, True),
        ("placebo_treatment_refuter", 0.01, False),
        ("random_common_cause", 0.40, True),
        ("data_subset_refuter", 0.01, False),
        ("add_unobserved_common_cause", None, None),
    ],
)
def test_refutation_pass_criterion(refuter, p_value, expected):
    assert inf._interpret_refutation_pass({"p_value": p_value}, refuter) is expected


def test_model_frame_encodes_categoricals_instead_of_dropping_rows():
    df = pd.DataFrame({"MENOPAUSE": ["Pre", "Post", None, "Post"], "AGE": [40.0, None, 60.0, 70.0]})
    out, debug = inf._coerce_model_df(df, ["MENOPAUSE", "AGE"])
    assert len(out) == 4
    assert debug["categorical_encoded"] == ["MENOPAUSE"]
    assert out["AGE"].tolist()[1] == pytest.approx(60.0)


# ----------------------------------------------------------------------
# End-to-end estimation and refutation
# ----------------------------------------------------------------------

@pytest.mark.slow
@requires_modern_dowhy
def test_backdoor_adjustment_recovers_true_effect(confounded_inputs, runtime_paths):
    data, graph = confounded_inputs
    summary = inf._run_inference_impl(_config(data, graph, runtime_paths, ["T"], ["Y"]))
    assert not summary["skipped"]
    (pair,) = summary["pairs"]
    assert pair["backdoor_vars"] == ["Z"]
    assert pair["estimate_value"] == pytest.approx(CONFOUNDED_TRUE_ATE, abs=0.15)


@pytest.mark.slow
@requires_modern_dowhy
def test_three_paper_refuters_run_and_pass_on_a_correct_model(confounded_inputs, runtime_paths):
    data, graph = confounded_inputs
    summary = inf._run_inference_impl(_config(data, graph, runtime_paths, ["T"], ["Y"]))
    refuters = {r["refuter_name"]: r for r in summary["pairs"][0]["refuters"]}
    assert set(refuters) == set(PAPER_REFUTERS)
    for name, r in refuters.items():
        assert r["error"] is None, name
        assert r["passes"] is True, (name, r.get("p_value"))


@pytest.mark.slow
@requires_modern_dowhy
def test_result_files_are_written_per_pair(confounded_inputs, runtime_paths):
    data, graph = confounded_inputs
    summary = inf._run_inference_impl(_config(data, graph, runtime_paths, ["T"], ["Y"]))
    result_dir = Path(summary["result_dir"])
    pair_dir = Path(summary["pairs"][0]["pair_dir"])
    assert (result_dir / "summary.json").exists()
    assert (result_dir / "graph_used.dot").exists()
    for name in ["identified_estimand.txt", "estimate.txt", "estimate_metadata.json"]:
        assert (pair_dir / name).exists(), name
    for refuter in PAPER_REFUTERS:
        assert (pair_dir / f"refuter__{refuter}.json").exists(), refuter


@pytest.mark.slow
@requires_modern_dowhy
def test_pair_without_directed_path_yields_null_estimate(tmp_path, runtime_paths):
    frame = make_confounded_frame()
    frame["W"] = range(len(frame))
    data = tmp_path / "d.tsv"
    frame.to_csv(data, sep="\t", index=False)
    graph = tmp_path / "g.txt"
    graph.write_text("Z --> T\nZ --> Y\nT --> Y\nW --> Z\n")
    summary = inf._run_inference_impl(_config(data, graph, runtime_paths, ["Y"], ["W"], refuters=[]))
    (pair,) = summary["pairs"]
    assert pair["estimate_value"] == pytest.approx(0.0)


@pytest.mark.slow
@requires_modern_dowhy
def test_variables_missing_from_graph_are_skipped_with_reason(confounded_inputs, runtime_paths):
    """Mirrors pairs whose variable was removed by the collinearity defence."""
    data, graph = confounded_inputs
    summary = inf._run_inference_impl(
        _config(data, graph, runtime_paths, ["T", "REMOVED"], ["Y"], all_pairs=True, refuters=[])
    )
    assert [p["treatment"] for p in summary["pairs"]] == ["T"]
    (skipped,) = summary["skipped"]
    assert skipped["treatment"] == "REMOVED"
    assert skipped["reason"].startswith("treatment_or_outcome_not_in_graph")


@pytest.mark.slow
@requires_modern_dowhy
@pytest.mark.parametrize(
    "method, params",
    [
        ("backdoor.propensity_score_stratification", {"num_strata": 20, "clipping_threshold": 10, "target_units": "ate"}),
        ("backdoor.propensity_score_matching", {"target_units": "ate"}),
    ],
)
def test_propensity_score_estimators_run_on_binary_treatment(tmp_path, runtime_paths, method, params):
    data = tmp_path / "binary.tsv"
    make_confounded_frame(binary_treatment=True).to_csv(data, sep="\t", index=False)
    graph = tmp_path / "g.txt"
    graph.write_text("Z --> T\nZ --> Y\nT --> Y\n")
    summary = inf._run_inference_impl(_config(data, graph, runtime_paths, ["T"], ["Y"], method=method, estimate_params=params, refuters=[]))
    assert not summary["skipped"], summary["skipped"]
    assert summary["pairs"][0]["estimate_value"] == pytest.approx(CONFOUNDED_TRUE_ATE, abs=0.5)


@pytest.mark.slow
@requires_modern_dowhy
def test_public_entry_point_runs_in_isolated_subprocess(confounded_inputs, runtime_paths):
    data, graph = confounded_inputs
    messages = []
    summary = inf.run_inference(
        _config(data, graph, runtime_paths, ["T"], ["Y"], refuters=["placebo_treatment_refuter"]),
        progress_callback=lambda msg, _p: messages.append(msg),
    )
    assert summary["pairs"][0]["estimate_value"] == pytest.approx(CONFOUNDED_TRUE_ATE, abs=0.15)
    assert any("Subprocesso iniciado" in m for m in messages)
