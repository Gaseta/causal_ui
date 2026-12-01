"""Preprocessing: raw MAF + clinical files -> pathway-level matrix (paper, Section 3.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.domain.models import RuntimePaths
from src.services import preprocessing_service as pp

from conftest import PROJECT_ROOT, cohort_config


# ----------------------------------------------------------------------
# Helper-level behaviour
# ----------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw, expected",
    [
        ("TP53", "TP53"),
        (" tp53 ", "TP53"),
        ("TP53|7157", "TP53"),
        ("KRAS;KRAS2", "KRAS"),
        ("ENSG00000141510.17", "ENSG00000141510"),
        ("NA", ""),
        (None, ""),
        (float("nan"), ""),
    ],
)
def test_gene_symbols_are_normalised_before_matching(raw, expected):
    assert pp._normalize_gene_symbol(raw) == expected


def test_comment_header_lines_are_detected(tmp_path):
    path = tmp_path / "maf.txt"
    path.write_text("#version 2.4\n#another\nHugo_Symbol\tTumor_Sample_Barcode\nTP53\tS1\n")
    assert pp._detect_skiprows_by_comment(path) == 2


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("1:DECEASED", 1),
        ("0:LIVING", 0),
        ("Dead", 1),
        ("alive", 0),
        ("1", 1),
        ("0.0", 0),
        ("something else", pd.NA),
    ],
)
def test_binary_outcome_inference(raw, expected):
    value = pp._infer_binary_outcome_value(raw)
    if expected is pd.NA:
        assert value is pd.NA
    else:
        assert value == expected


def test_stage_roman_numerals_become_ordinal_integers():
    df = pd.DataFrame({"STAGE": ["Stage I", "Stage III", "stage iv", "Tx", None]})
    pp._apply_stage_roman(df, ["STAGE"], pp.PreprocessingConfig.__dataclass_fields__["stage_roman_regex"].default, "TEST")
    assert df["STAGE"].tolist()[:3] == [1, 3, 4]
    assert df["STAGE"].isna().tolist()[3:] == [True, True]


def test_equal_width_discretisation_replaces_column_in_place():
    df = pd.DataFrame({"AGE": np.linspace(20, 80, 61)})
    pp._apply_discretization(df, ["AGE"], bins=3, label="TEST")
    assert list(df.columns) == ["AGE"]
    assert df["AGE"].nunique() == 3


def test_undefined_categorical_tokens_drop_rows():
    df = pd.DataFrame({"T_STAGE": ["T1", "Tx", "T2", "Unknown", "  not available "]})
    out = pp._apply_drop_undefined(df, ["T_STAGE"], "TEST")
    assert out["T_STAGE"].tolist() == ["T1", "T2"]


def test_iqr_outlier_filter_removes_upper_tail():
    df = pd.DataFrame({"TMB": [1, 2, 2, 3, 3, 4, 100]})
    out = pp._apply_outliers_iqr(df, {"TMB": 1.5}, "TEST")
    assert 100 not in out["TMB"].tolist()
    assert len(out) == 6


def test_shipped_driver_list_is_loaded_and_excludes_passenger_genes(runtime_paths, synthetic_cohort):
    cfg = cohort_config(synthetic_cohort, runtime_paths)
    pp._apply_default_reference_files(cfg)
    drivers = pp.read_driver_genes(cfg)
    assert {"TP53", "PIK3CA", "KRAS"} <= drivers
    assert "TTN" not in drivers


def test_reactome_reference_files_resolve_from_data_dir(runtime_paths):
    for key in ("drivers", "geneset", "networks", "gmt"):
        resolved = pp.resolve_reference_file(runtime_paths, key)
        assert resolved is not None and resolved.exists(), key


# ----------------------------------------------------------------------
# Full pipeline with the coverage filter (strategy used in the paper)
# ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def coverage_run(tmp_path_factory, synthetic_cohort):
    paths = RuntimePaths.build(project_root=PROJECT_ROOT, workdir=tmp_path_factory.mktemp("pp_work"))
    cfg = cohort_config(synthetic_cohort, paths, coverage_min_fraction=0.80)
    result = pp.prepare_data(cfg)
    return cfg, result


def _pathway_columns(combined: pd.DataFrame, cohort: dict) -> list:
    clinical = set(cohort["sample_df"].columns) | set(cohort["patient_df"].columns)
    return [c for c in combined.columns if c not in clinical]


@pytest.mark.slow
def test_pipeline_writes_expected_artefacts(coverage_run):
    _, result = coverage_run
    assert result["combined_df_path"].exists()
    assert result["group_resume_path"].exists()
    assert result["dataset_paths"], "at least one per-pathway dataset should be written"
    assert all(p.exists() for p in result["dataset_paths"])


@pytest.mark.slow
def test_combined_matrix_has_one_row_per_patient_and_no_missing_pathway_values(coverage_run, synthetic_cohort):
    _, result = coverage_run
    combined = result["combined_df"]
    assert combined.index.name == "PATIENT_ID"
    assert combined.index.is_unique
    # Patients with SEX == "Unknown" are removed by the default undefined-value filter.
    assert not (set(combined.index) & synthetic_cohort["excluded_patients"])
    assert len(combined) == len(synthetic_cohort["patient_df"]) - len(synthetic_cohort["excluded_patients"])

    pathway_cols = _pathway_columns(combined, synthetic_cohort)
    assert pathway_cols, "coverage filter should retain at least one pathway"
    assert int(combined[pathway_cols].isna().sum().sum()) == 0


@pytest.mark.slow
def test_every_retained_pathway_meets_the_coverage_threshold(coverage_run, synthetic_cohort):
    cfg, result = coverage_run
    combined = result["combined_df"]
    for col in _pathway_columns(combined, synthetic_cohort):
        coverage = float((combined[col] > 0).mean())
        assert coverage >= cfg.coverage_min_fraction, f"{col}: coverage {coverage:.2f}"


@pytest.mark.slow
def test_pathway_values_are_driver_mutation_counts(coverage_run, synthetic_cohort):
    """Each cell equals |driver genes mutated in the sample ∩ genes of the pathway|."""
    cfg, result = coverage_run
    combined = result["combined_df"]
    gene_sets, _ = pp.load_pathway_hierarchy(cfg)
    for name, genes in pp._parse_gmt(cfg.pathway_gmt_file).items():
        gene_sets.setdefault(name, genes)

    sample_by_patient = dict(zip(synthetic_cohort["sample_df"]["PATIENT_ID"], synthetic_cohort["sample_df"]["SAMPLE_ID"]))
    pathway_cols = _pathway_columns(combined, synthetic_cohort)
    for col in pathway_cols[:15]:
        genes = set(gene_sets[col])
        for patient_id, value in combined[col].items():
            mutated = synthetic_cohort["sample_genes"][sample_by_patient[patient_id]]
            assert int(value) == len(mutated & genes), (col, patient_id)


@pytest.mark.slow
def test_clinical_transformations_are_applied_in_place(coverage_run):
    _, result = coverage_run
    combined = result["combined_df"]
    assert set(pd.to_numeric(combined["OS_STATUS"]).unique()) <= {0, 1}
    assert set(pd.to_numeric(combined["TUMOR_STAGE"]).unique()) <= {1, 2, 3, 4}
    assert not any(c.endswith(("__binary", "__num", "__discrete")) for c in combined.columns)


@pytest.mark.slow
def test_stricter_coverage_threshold_retains_fewer_pathways(tmp_path_factory, synthetic_cohort, coverage_run):
    _, loose = coverage_run
    paths = RuntimePaths.build(project_root=PROJECT_ROOT, workdir=tmp_path_factory.mktemp("pp_strict"))
    strict = pp.prepare_data(cohort_config(synthetic_cohort, paths, coverage_min_fraction=0.99))
    n_loose = len(_pathway_columns(loose["combined_df"], synthetic_cohort))
    n_strict = len(_pathway_columns(strict["combined_df"], synthetic_cohort))
    assert n_strict < n_loose
