# CausalPathExplorer

**Integrating pathway-based representation, causal discovery and causal inference for cancer genomics.**

CausalPathExplorer is a web application that runs a complete causal-analysis pipeline over cancer
genomics data in one execution. It turns raw somatic-mutation and clinical files into a
pathway-level feature matrix, learns a causal graph over clinical and pathway variables, and
estimates the effects implied by that graph, checking each estimate with refutation tests.

The platform reuses established components rather than reimplementing them: discovery is
delegated to [causal-learn](https://github.com/py-why/causal-learn) and
[py-tetrad](https://github.com/cmu-phil/py-tetrad); identification, estimation and refutation are
delegated to [DoWhy](https://github.com/py-why/dowhy); and the pathway hierarchy comes from
[Reactome](https://reactome.org). Its contribution is the integration layer between them:

1. an automated path from raw mutation and clinical files to a pathway-level matrix that meets the
   requirements of causal discovery algorithms;
2. the hand-off of the discovered graph into identification, effect estimation and refutation within
   a single execution;
3. delivery as a configurable, containerised web application, so that users without a computational
   background can run the pipeline.

---

## Contents

- [Methods](#methods)
- [Installation](#installation)
- [Usage](#usage)
- [Input data](#input-data)
- [Outputs](#outputs)
- [Reproducing the paper](#reproducing-the-paper)
- [Testing](#testing)
- [Project structure](#project-structure)
- [Next steps](#next-steps)
- [Licence and acknowledgements](#licence-and-acknowledgements)

---

## Methods

The pipeline has three modules: preprocessing, causal discovery and causal inference. Each module
makes its result available for download before the next one reads it, so that they can also be run
independently. The discovered graph is the only artefact passed from discovery to inference.

### 1. Preprocessing and pathway-based representation

Implemented in [`src/services/preprocessing_service.py`](src/services/preprocessing_service.py).

- **Data integration.** Patient-level clinical data, sample-level data and somatic mutations in
  Mutation Annotation Format (MAF) are joined into one row per patient. Files follow the cBioPortal
  layout (comment header lines starting with `#` are detected automatically). Studies can be uploaded
  or downloaded directly from the [cBioPortal Datahub](https://github.com/cBioPortal/datahub) by
  study identifier (e.g. `brca_metabric`).
- **Gene filtering.** Mutations are restricted to a curated list of cancer driver genes
  (Vogelstein et al., 2013), and a binary mutation matrix is built across samples.
- **Pathway mapping and aggregation.** Genes are mapped to Reactome pathways
  (`ReactomePathways.gmt` and a pre-computed pathway hierarchy). For each patient and pathway, the
  feature value is the **number of mutated driver genes in the pathway's gene set**. Counting was
  preferred to binary indicators, which discard the difference between one and several affected
  drivers. Expression-based scores (GSVA, Pathifier, PARADIGM) cannot be applied to discrete
  mutation events.
- **Pathway selection.** Pathways are retained only when they cover a minimum share of patients
  (80 % in the paper). This produces a dense, fully observed matrix without artificial missingness.
- **Clinical variables.** Clinical variables undergo normalisation, discretisation and encoding,
  depending on the requirements of the causal discovery algorithm. The result is a combined dataset
  with one row per patient-sample.

### 2. Causal discovery

Implemented in [`src/services/discovery_service.py`](src/services/discovery_service.py).

Before any algorithm runs, the matrix goes through several safeguards:

- categorical variables are detected and encoded automatically;
- missing values are handled by differentiated strategies: zero imputation for pathway features and
  statistical summaries for clinical variables;
- zero-variance variables receive a small perturbation;
- collinear features are removed. Without this step, Fisher Z fails on a singular correlation
  matrix when two pathway features have identical mutation counts under a given gene panel.

Available algorithms: **PC** (stable), **FGES** and **FCI**, delegated to causal-learn and py-tetrad.

Independence tests: Fisher Z under approximate Gaussianity, and Chi-square and G-square for
discrete variables.

PC does not require a parametric score to be fixed in advance. Its output is an equivalence class
(CPDAG), so orientation ambiguity remains visible instead of being resolved into a single graph.
Undirected edges mark orientations that the data cannot resolve.

### 3. Causal inference

Implemented in [`src/services/inference_service.py`](src/services/inference_service.py).

For each treatment–outcome pair, the platform builds a DoWhy causal model from the discovered
graph, identifies valid adjustment sets, estimates the corresponding causal effect, and runs the
selected refuters. The user selects treatment and outcome variables, or generates the pairs
exhaustively over all non-identifier variables. No temporal ordering or plausibility constraint is
imposed, so restricting the analysis to treatments that can actually be intervened on is the
user's responsibility.

- **Graph resolution.** Before inference, the discovered CPDAG is resolved into a DAG by orienting
  each undirected edge according to the topological order returned by the PC algorithm. The result is one
  member of the Markov equivalence class, and choosing it is a deliberate identifying assumption.
- **Estimators:** linear regression with backdoor adjustment, propensity-score estimators and
  double machine learning. Linear regression is the reference: it is a transparent baseline whose
  coefficients can be read directly on the scale of the features. The more flexible estimators are
  better suited to confirmatory analyses with a pre-specified treatment.
- **Refuters:** placebo treatment, random common cause and data subset. Refutation tests indicate
  the stability of the estimated effects and help identify potential biases inherent to
  observational data.
- **Robustness criterion.** An estimate is considered robust when the placebo refuter fails to
  reject the null hypothesis of no effect and the invariance refuters report an effect statistically
  indistinguishable from the original.

## Installation

### Requirements

| Component | Version | Purpose |
|---|---|---|
| Python | 3.11 (Docker image); the test suite also passes on 3.12 | runtime |
| Java (JDK) | ≥ 17 | py-tetrad; without it, discovery falls back to causal-learn |
| Graphviz | any | PNG rendering of the causal graph (optional) |
| DoWhy | ≥ 0.9 | identification, estimation and refutation |

### Docker (recommended)

```bash
docker compose build
docker compose up          # http://localhost:8501
docker compose down
```

The image is based on `python:3.11-slim` and includes OpenJDK 21 and Graphviz. On Apple Silicon
and other ARM hosts, build the image for `linux/amd64`:

```bash
DOCKER_DEFAULT_PLATFORM=linux/amd64 docker compose build
DOCKER_DEFAULT_PLATFORM=linux/amd64 docker compose up
```

### Local environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py       # http://localhost:8501
```

## Usage

The interface (currently in Portuguese) has three tabs, one per module:

1. **Pré-processamento.** Upload the MAF, clinical-sample and clinical-patient files, or enter a
   cBioPortal Datahub study identifier. Select the identifier and clinical columns, configure the
   clinical transformations and the pathway selection, and run. The result (`CombinedDF.tsv`) is
   passed to the next tab automatically and can be downloaded as a ZIP file.
2. **Descoberta causal.** Use the CombinedDF from step 1 or upload any CSV/TSV, then choose the
   algorithm and its parameters. The graph is shown and can be downloaded.
3. **Inferência causal.** Use the dataset and graph from the previous steps or upload them (DOT or
   TETRAD edge list). Choose the estimator, the treatment and outcome variables (or tick *test all
   combinations*), and the refuters.

For example, the configuration used in the paper is: pathway selection by coverage (the
`coverage_dense` option, which is not the UI default) with an 80 % threshold; PC
with Fisher Z, α = 0.10 and a maximum conditioning-set size of 3; linear regression with backdoor
adjustment; and the placebo, random-common-cause and data-subset refuters.

## Input data

| File | Required columns | Notes |
|---|---|---|
| Mutations (MAF) | gene symbol (e.g. `Hugo_Symbol`), sample identifier (e.g. `Tumor_Sample_Barcode`) | HGNC symbols; `TP53\|7157`-style values are normalised |
| Clinical sample | patient identifier, sample identifier | plus any sample-level covariates (e.g. `TMB_NONSYNONYMOUS`) |
| Clinical patient | patient identifier | plus any patient-level covariates (e.g. `AGE_AT_DIAGNOSIS`, `OS_STATUS`) |

The discovery and inference tabs also accept any tabular dataset (CSV/TSV) whose first column is
an identifier or a feature.

Reference files in [`data/`](data):

| File | Content |
|---|---|
| `NCG_cancerdrivers_systemslevelproperties.tsv` | curated cancer driver genes (column `symbol`) |
| `ReactomePathways.gmt` | Reactome gene sets |
| `pathwayGeneSet.pickle`, `pathwayNetworks.pickle` | Reactome gene sets and super-pathway hierarchy (networkx graphs) |

## Outputs

All outputs are written to a temporary working directory, whose path is shown in the sidebar, and
can be downloaded as ZIP archives.

| Module | Files |
|---|---|
| Preprocessing | `tables/datasets/CombinedDF.tsv` (patients × clinical + pathway features), one TSV per retained pathway, `tables/group_resume.tsv` (per-pathway summary), `tables/patient_vs_pathways.tsv` |
| Discovery | `causal_discovery/<algo>/<algo>_edges.txt` (TETRAD), `<algo>.dot`, `<algo>.png`, `columns_used.txt`, `prep_debug.json` (imputation, encoding, collinearity decisions), `run_debug.json` (library used), `run_config.json` |
| Inference | `causal_results/inference/summary.json`, `graph_used.dot`, and per pair: `identified_estimand.txt`, `estimate_metadata.json`, `refuter__<name>.json` |

## Reproducing the paper

Step-by-step commands for the METABRIC running example (including both sensitivity analyses) and
for the LUAD comparison with Ramos et al. (2024), together with the expected values, are in
[`tests/scenarios/README.md`](tests/scenarios/README.md), which also lists the reference files
used in each analysis.

## Testing

The automated suite uses synthetic data with a known causal structure. It checks each module
against ground truth: pathway counts, recovery of the true skeleton and v-structure with PC, FGES
and FCI and each independence test, backdoor estimates within tolerance of the true effect, and
the three refuters. The cBioPortal download is tested offline. The suite does not use the cohorts
analysed in the paper.

```bash
pip install pytest
pytest tests                 # full suite (~1 min)
pytest tests -m "not slow"   # unit-level checks only
```

## Project structure

```
app.py                         Streamlit entry point
src/
  domain/models.py             configuration dataclasses
  services/
    preprocessing_service.py   raw files → pathway-level matrix
    cbioportal_fetcher.py      cBioPortal Datahub download
    discovery_service.py       matrix safeguards, discovery engines, graph export
    inference_service.py       DoWhy identification, estimation, refutation
    parameter_registry.py      algorithms, estimators and refuters exposed in the UI
    graph_utils.py, io_utils.py, archive_service.py, pyarrow_compat.py
  ui/                          Streamlit pages (one per module)
data/                          Reactome and driver-gene reference files
tests/                         automated test suite (synthetic data)
tests/scenarios/               instructions and scripts to reproduce the paper's analyses
```

## Next steps

Planned developments of the platform:

- **Sensitivity analysis across algorithms.** Compare PC against score-based (GES, FGES) and
  permutation-based algorithms, each with an independence test suited to the variable type: Fisher Z
  for continuous variables, Chi-square or G-test for discrete variables, and mixed tests, such as the
  conditional Gaussian test, when both types are present.
- **Systematic comparison of configurations.** Report results across algorithms, independence tests
  and encodings of categorical variables, and across significance levels α ∈ {0.01, 0.05, 0.10}.
- **False discovery rate control.** Add a multiple-testing correction for the conditional
  independence tests run during discovery.
- **Refutation reporting.** Report the full distribution of refuter statistics, in addition to the
  number of estimates that pass each test.
- **Additional data modalities** and a more comprehensive experimental evaluation.

## Licence and acknowledgements

Released under the MIT licence. The source code of the version used in the paper is tagged on
GitHub: <https://github.com/Gaseta/causal_ui>.

Developed at the Instituto de Ciências Matemáticas e de Computação, Universidade de São Paulo
(ICMC-USP), and the Instituto Federal de São Paulo (IFSP). The authors acknowledge support from
the São Paulo Research Foundation (FAPESP), the Brazilian National Research and Technology Council
(CNPq) and the Brazilian Federal Agency for Support and Evaluation of Graduate Education (CAPES).
