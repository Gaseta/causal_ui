# Reproducing the paper's analyses

This folder contains instructions and two helper scripts for re-running the two
analyses reported in the paper. They are kept apart from the automated test
suite (`tests/test_*.py`), which uses synthetic data only.

| Scenario | Paper section | Data | Provided by |
|---|---|---|---|
| A. METABRIC end-to-end run (with Chi-square and TMB-removal sensitivity analyses) | 4 and 5 | cBioPortal Datahub `brca_metabric`; tertile-discretised dataset for the Chi-square analysis | downloaded automatically; **tertile dataset added to the repository** |
| B. Comparison with Ramos et al. (2024) on LUAD | 4.1 | preprocessed LUAD dataset and reference graph from Ramos et al. | **added to the repository** |

The helper scripts call the same service functions as the Streamlit pages:

- `run_pipeline.py`: `preprocess`, `discover`, `infer` and `summarise` sub-commands (`--help` on each).
- `compare_graphs.py`: edge counts, shared skeleton, precision, recall, Jaccard index and orientation agreement between two graphs. It accepts TETRAD edge lists and DOT files from either discovery engine.

Every command below is run from the repository root. Write outputs to a folder
outside the repository, or to `tests/scenarios/runs/`, which is git-ignored.

### Files to add

| Path | Content | Used in |
|---|---|---|
| `metabric/CombinedDF_tertiles.tsv` | the METABRIC dataset discretised into tertiles, exactly as used for the Chi-square analysis | A.3 |
| `metabric/reference/` | the artefacts of the run reported in the paper: `pc.dot`, `pc_edges.txt`, `run_debug.json`, `run_config.json`, `prep_debug.json` (Fisher Z and Chi-square runs) and the inference `summary.json` | A.2–A.5 (reference for comparison) |
| `luad_ramos2024/CombinedDF.tsv` | the preprocessed LUAD dataset from Ramos et al. (2024) | B |
| `luad_ramos2024/ramos2024_edges.txt` | the 16-edge reference graph from Ramos et al. (2024) | B |

Details for each file are given in the corresponding section below.

---

## 0. Prerequisites

1. Use an environment built from `requirements.txt` with DoWhy ≥ 0.9. To check:

   ```bash
   pytest tests/test_inference.py::test_installed_dowhy_accepts_networkx_graphs
   ```

2. Java ≥ 17 is needed for py-tetrad. The library used by each run is recorded as
   `engine_used` in `outputs/causal_discovery/<algo>/run_debug.json`.

3. Graphviz (`dot`) is optional and is used only to render the PNG.

4. The Docker image is the reference environment. With the application running
   (`docker compose up -d`), any command below can be run inside the container by
   prefixing it with `docker compose exec causal-ui`. The repository is mounted at `/app`.

---

## A. METABRIC (Sections 4 and 5)

### A.1 Preprocessing

```bash
python tests/scenarios/run_pipeline.py preprocess \
  --cbioportal brca_metabric \
  --clinical AGE_AT_DIAGNOSIS INFERRED_MENOPAUSAL_STATE TUMOR_STAGE OS_STATUS TMB_NONSYNONYMOUS \
  --binary-outcome OS_STATUS \
  --strategy coverage_dense --coverage 0.80 \
  --out tests/scenarios/runs/metabric/pre
```

The script finds out which clinical file holds each column. The equivalent
settings in the UI are:

| UI control | Value |
|---|---|
| Data source | cBioPortal Datahub, `brca_metabric` |
| Clinical columns | the five above, plus `PATIENT_ID` and `SAMPLE_ID` |
| Convert outcome to binary | on, column `OS_STATUS`, automatic mapping |
| Pathway value strategy | **third option, coverage (`coverage_dense`)**. The UI default is `fisher_dense`. |
| Minimum coverage | 0.80 |

**Check against Table 2:** 2,356 patients, 16 variables (5 clinical and 11 pathway counts),
pathway counts in the range 0–19, `AGE_AT_DIAGNOSIS` in 21.9–96.3, `INFERRED_MENOPAUSAL_STATE`
Pre/Post, `TUMOR_STAGE` 0–4, `OS_STATUS` 0/1 and `TMB_NONSYNONYMOUS` in 0.0–104.6.
The final row count depends on the undefined-value filter (on by default in both the UI
and the script). If it differs, compare the `row_filters` and `drop_undefined` messages printed to the log.

### A.2 Discovery with PC and Fisher Z (Figure 3)

```bash
DS=tests/scenarios/runs/metabric/pre/outputs/tables/datasets/CombinedDF.tsv
python tests/scenarios/run_pipeline.py discover --dataset $DS \
  --algorithm pc --indep-test fisherz --alpha 0.10 --max-k 3 \
  --out tests/scenarios/runs/metabric/fisherz
```

**Check against Figure 3:** one pathway removed by the collinearity defence (`collinearity removed` line),
15 effective variables, 28 edges (6 clinical–clinical, 7 clinical–pathway, 15 pathway–pathway),
and `TMB_NONSYNONYMOUS` receiving incoming edges from five pathway features (Developmental Biology,
Disease, Gene expression (Transcription), Immune System, Signal Transduction):

```bash
G=tests/scenarios/runs/metabric/fisherz/outputs/causal_discovery/pc/pc.dot
python tests/scenarios/compare_graphs.py $G $G --parents-of TMB_NONSYNONYMOUS
```

### A.3 Sensitivity to the independence test (Section 4)

The paper discretises continuous and count variables into tertiles before running
PC with Chi-square. Use the discretised dataset from the original analysis,
`tests/scenarios/metabric/CombinedDF_tertiles.tsv` (see [Files to add](#files-to-add)):

```bash
python tests/scenarios/run_pipeline.py discover \
  --dataset tests/scenarios/metabric/CombinedDF_tertiles.tsv \
  --algorithm pc --indep-test chisq --alpha 0.10 --max-k 3 \
  --out tests/scenarios/runs/metabric/chisq

python tests/scenarios/compare_graphs.py \
  tests/scenarios/runs/metabric/chisq/outputs/causal_discovery/pc/pc.dot \
  tests/scenarios/runs/metabric/fisherz/outputs/causal_discovery/pc/pc.dot \
  --parents-of TMB_NONSYNONYMOUS
```

**Check:** 29 edges compared with 28, 21 shared adjacencies, Jaccard 0.58, the same orientation on 12 of 21,
the same five pathway features recovered as parents of `TMB_NONSYNONYMOUS` under both tests, and the
clinical–clinical backbone preserved.

### A.4 Sensitivity to the TMB construction (Section 5)

```bash
python tests/scenarios/run_pipeline.py discover --dataset $DS \
  --algorithm pc --indep-test fisherz --alpha 0.10 --max-k 3 \
  --drop-columns TMB_NONSYNONYMOUS \
  --out tests/scenarios/runs/metabric/no_tmb

python tests/scenarios/compare_graphs.py \
  tests/scenarios/runs/metabric/no_tmb/outputs/causal_discovery/pc/pc.dot \
  tests/scenarios/runs/metabric/fisherz/outputs/causal_discovery/pc/pc.dot
```

**Check:** all 22 edges of the original graph that do not involve TMB are preserved (5 of 5
clinical–clinical and 15 of 15 pathway–pathway), and 4 additional edges appear, mostly connecting
Developmental Biology, Immune System and Disease.

### A.5 Inference (Table 3)

```bash
python tests/scenarios/run_pipeline.py infer --dataset $DS \
  --graph tests/scenarios/runs/metabric/fisherz/outputs/causal_discovery/pc/pc.dot \
  --method backdoor.linear_regression \
  --out tests/scenarios/runs/metabric/inference
```

The command uses every non-identifier column as both treatment and outcome, which
matches the UI with *"Testar todas as combinações"* ticked and empty selections. It
runs the three refuters with the UI defaults.

**Check against Table 3:** 240 pairs evaluated; 30 skipped because the treatment or outcome was
removed by the collinearity defence; 210 identified and estimated; 40 non-zero estimates, all
passing 3/3 refuters. The largest effects are:

| Treatment | Outcome | ATE |
|---|---|---|
| Gene expression (Transcription) | TMB | +1.58 |
| Immune System | TMB | +1.41 |
| Generic Transcription Pathway | TMB | +1.31 |
| Disease | TMB | +1.03 |
| Cytokine Signaling in Immune System | Signaling by Interleukins | +0.91 |
| Innate Immune System | Disease | +0.79 |
| Tumour stage | Survival status | +0.05 |
| Age at diagnosis | Menopausal state | −0.02 |

To print the summary again later:

```bash
python tests/scenarios/run_pipeline.py summarise \
  --summary tests/scenarios/runs/metabric/inference/outputs/causal_results/inference/summary.json
```

---

## B. Comparison with Ramos et al. (2024) on LUAD (Section 4.1)

### B.1 Files to add

Place these files in `tests/scenarios/luad_ramos2024/`:

| File | Content |
|---|---|
| `CombinedDF.tsv` | The preprocessed LUAD dataset released by Ramos et al.: 1,044 patients, 7 clinical variables and 12 pathway features. First column is the patient identifier, tab-separated. |
| `ramos2024_edges.txt` | The 16-edge graph reported by Ramos et al., one edge per line in TETRAD text (`A --> B`, `A --- B`). Node names must match the dataset columns; use `--rename old=new` in `compare_graphs.py` otherwise. |

If the original files use another format (for example a CSV dataset or a DOT/PNG graph),
convert them to the format above or contact the maintainers.

### B.2 Run

```bash
python tests/scenarios/run_pipeline.py discover \
  --dataset tests/scenarios/luad_ramos2024/CombinedDF.tsv \
  --algorithm pc --indep-test chisq --alpha 0.10 --max-k 3 \
  --out tests/scenarios/runs/luad/chisq

python tests/scenarios/compare_graphs.py \
  tests/scenarios/runs/luad/chisq/outputs/causal_discovery/pc/pc.dot \
  tests/scenarios/luad_ramos2024/ramos2024_edges.txt
```

**Check against Table 4 and Figure 4:** 25 edges in this platform and 16 in the reference, 5 shared,
precision 0.20, recall 0.31, and the same orientation on 1 of 5; 11 edges only in the reference and
20 only in this platform. The shared adjacencies should be SPY–Smoking, Sex–Smoking, Age–Status,
Stage–Status, and Cellular responses to stimuli (OIS) – Programmed Cell Death (NOXA). Only
SPY → Smoking has the same orientation; the two adjacencies involving Status are left undirected
by this platform.
