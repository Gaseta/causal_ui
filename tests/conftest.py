"""Shared fixtures for the CausalPathExplorer test suite.

Every dataset used here is synthetic and generated with a fixed seed, so the
ground-truth causal structure (and therefore the expected discovery and
inference results) is known in advance. The real cohorts discussed in the
accompanying paper (METABRIC, LUAD) are deliberately *not* used here; see
``tests/scenarios/README.md`` for how to reproduce those analyses.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.domain.models import FileSelection, PreprocessingConfig, RuntimePaths  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: runs a full pipeline stage (preprocessing over Reactome, JVM start-up, subprocess).",
    )


# ----------------------------------------------------------------------
# Runtime paths
# ----------------------------------------------------------------------

@pytest.fixture
def runtime_paths(tmp_path: Path) -> RuntimePaths:
    """Isolated output tree; reference files still resolve from ``<repo>/data``."""
    return RuntimePaths.build(project_root=PROJECT_ROOT, workdir=tmp_path / "work")


# ----------------------------------------------------------------------
# Linear-Gaussian SEM with known structure
# ----------------------------------------------------------------------
#
#   A --> B --> C          (chain; A–B and B–C are not orientable by PC)
#         B --> E <-- D    (collider; orientable by PC)
#
# Total effects: A->C = 2.0 * 1.5 = 3.0, B->C = 1.5, B->E = 1.0, D->E = 1.0,
# A->E = 2.0. D has no directed path to C (true effect 0).

SEM_TRUE_SKELETON = {
    frozenset({"A", "B"}),
    frozenset({"B", "C"}),
    frozenset({"B", "E"}),
    frozenset({"D", "E"}),
}


def make_sem_frame(n: int = 1000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    b = 2.0 * a + rng.normal(size=n)
    c = 1.5 * b + rng.normal(size=n)
    d = rng.normal(size=n)
    e = b + d + rng.normal(size=n)
    return pd.DataFrame(
        {
            "PATIENT_ID": [f"P{i:04d}" for i in range(n)],
            "A": a,
            "B": b,
            "C": c,
            "D": d,
            "E": e,
        }
    )


@pytest.fixture
def sem_frame() -> pd.DataFrame:
    return make_sem_frame()


@pytest.fixture
def sem_dataset_path(tmp_path: Path, sem_frame: pd.DataFrame) -> Path:
    path = tmp_path / "sem.tsv"
    sem_frame.to_csv(path, sep="\t", index=False)
    return path


# ----------------------------------------------------------------------
# Confounded treatment/outcome for effect estimation
# ----------------------------------------------------------------------
#
#   Z --> T --> Y,  Z --> Y     with  Y = 2*T + 3*Z + noise
#
# A naive regression of Y on T is biased; adjusting for Z recovers 2.0.

CONFOUNDED_TRUE_ATE = 2.0


def make_confounded_frame(n: int = 1500, seed: int = 1, binary_treatment: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    if binary_treatment:
        t = (z + rng.normal(size=n) > 0).astype(int)
    else:
        t = 0.8 * z + rng.normal(size=n)
    y = CONFOUNDED_TRUE_ATE * t + 3.0 * z + rng.normal(size=n)
    return pd.DataFrame({"Z": z, "T": t, "Y": y})


# ----------------------------------------------------------------------
# Synthetic cBioPortal-style cohort (MAF + clinical sample + clinical patient)
# ----------------------------------------------------------------------

# Driver genes present both in the shipped NCG driver list and in Reactome,
# with per-sample mutation probabilities. TTN is a non-driver used to check
# that the driver filter is applied.
COHORT_DRIVER_RATES = {
    "TP53": 0.95,
    "PIK3CA": 0.60,
    "KRAS": 0.30,
    "PTEN": 0.30,
    "CDH1": 0.20,
    "GATA3": 0.20,
}
COHORT_NON_DRIVER = "TTN"
COHORT_SIZE = 40


def _write_with_comment_header(df: pd.DataFrame, path: Path, n_comment_lines: int) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for i in range(n_comment_lines):
            fh.write(f"#metadata line {i}\n")
        df.to_csv(fh, sep="\t", index=False)


@pytest.fixture(scope="session")
def synthetic_cohort(tmp_path_factory) -> dict:
    """Writes the three raw input files and returns paths plus the ground truth."""
    root = tmp_path_factory.mktemp("cohort")
    rng = np.random.default_rng(3)

    maf_rows = []
    sample_genes: dict = {}
    for i in range(COHORT_SIZE):
        sample_id = f"S{i:03d}"
        genes = {g for g, p in COHORT_DRIVER_RATES.items() if rng.random() < p}
        if not genes:
            genes = {"TP53"}
        sample_genes[sample_id] = genes
        for g in sorted(genes):
            maf_rows.append({"Hugo_Symbol": g, "Tumor_Sample_Barcode": sample_id, "Variant_Classification": "Missense_Mutation"})
        maf_rows.append({"Hugo_Symbol": COHORT_NON_DRIVER, "Tumor_Sample_Barcode": sample_id, "Variant_Classification": "Silent"})

    sample_df = pd.DataFrame(
        {
            "PATIENT_ID": [f"P{i:03d}" for i in range(COHORT_SIZE)],
            "SAMPLE_ID": [f"S{i:03d}" for i in range(COHORT_SIZE)],
            "TMB_NONSYNONYMOUS": rng.gamma(2.0, 2.0, COHORT_SIZE).round(2),
        }
    )
    # The last two patients carry an "Unknown" value, which the default
    # drop-undefined filter must remove.
    sex = ["Female"] * COHORT_SIZE
    sex[-2:] = ["Unknown", "Unknown"]
    patient_df = pd.DataFrame(
        {
            "PATIENT_ID": [f"P{i:03d}" for i in range(COHORT_SIZE)],
            "AGE_AT_DIAGNOSIS": rng.uniform(30, 90, COHORT_SIZE).round(1),
            "OS_STATUS": rng.choice(["0:LIVING", "1:DECEASED"], COHORT_SIZE),
            "TUMOR_STAGE": rng.choice(["Stage I", "Stage II", "Stage III", "Stage IV"], COHORT_SIZE),
            "SEX": sex,
        }
    )

    maf_path = root / "data_mutations.txt"
    sample_path = root / "data_clinical_sample.txt"
    patient_path = root / "data_clinical_patient.txt"
    _write_with_comment_header(pd.DataFrame(maf_rows), maf_path, 1)
    _write_with_comment_header(sample_df, sample_path, 4)
    _write_with_comment_header(patient_df, patient_path, 4)

    return {
        "root": root,
        "maf": maf_path,
        "sample": sample_path,
        "patient": patient_path,
        "sample_df": sample_df,
        "patient_df": patient_df,
        "sample_genes": sample_genes,
        "excluded_patients": {"P038", "P039"},
    }


def cohort_selection(cohort: dict) -> FileSelection:
    return FileSelection(
        maf_columns=["Hugo_Symbol", "Tumor_Sample_Barcode"],
        sample_columns=list(cohort["sample_df"].columns),
        patient_columns=list(cohort["patient_df"].columns),
        patient_id_col="PATIENT_ID",
        sample_id_col="SAMPLE_ID",
        maf_gene_col="Hugo_Symbol",
        maf_sample_col="Tumor_Sample_Barcode",
    )


def cohort_config(cohort: dict, paths: RuntimePaths, **overrides) -> PreprocessingConfig:
    kwargs = dict(
        paths=paths,
        mutations_file=cohort["maf"],
        clinical_sample_file=cohort["sample"],
        clinical_patient_file=cohort["patient"],
        selection=cohort_selection(cohort),
        pathway_value_strategy="coverage_dense",
        coverage_min_fraction=0.80,
        convert_outcome_to_binary=True,
        outcome_positive_regex="__auto__",
        outcome_binary_columns_patient=["OS_STATUS"],
        convert_stage_to_numeric=True,
        stage_roman_columns_patient=["TUMOR_STAGE"],
    )
    kwargs.update(overrides)
    return PreprocessingConfig(**kwargs)
