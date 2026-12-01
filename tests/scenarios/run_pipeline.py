"""Headless driver for the CausalPathExplorer services.

Runs the same service functions the Streamlit pages call, so a scenario can be
reproduced from the command line and re-run with identical parameters. See
``tests/scenarios/README.md`` for the exact commands used for each scenario.

Sub-commands
------------
preprocess  raw cBioPortal-style files (or a Datahub id) -> CombinedDF.tsv
discover    CombinedDF.tsv -> causal graph (edges, DOT, PNG, debug JSON)
infer       CombinedDF.tsv + graph -> DoWhy estimates and refutations
summarise   summary.json from ``infer`` -> counts reported in the paper
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.domain.models import (  # noqa: E402
    DiscoveryRunConfig,
    FileSelection,
    InferenceRunConfig,
    PreprocessingConfig,
    RuntimePaths,
)
from src.services.parameter_registry import REFUTER_SPECS  # noqa: E402

ID_COLUMNS = {"PATIENT_ID", "SAMPLE_ID", "TUMOR_SAMPLE_BARCODE", "CASE_ID"}
PAPER_REFUTERS = ["placebo_treatment_refuter", "random_common_cause", "data_subset_refuter"]


def _progress(message: str, _progress_value=None) -> None:
    if message:
        print(f"  {message}", flush=True)


def _paths(out_dir: Path) -> RuntimePaths:
    return RuntimePaths.build(project_root=PROJECT_ROOT, workdir=out_dir.resolve())


def _header(path: Path) -> list:
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line.startswith("#"):
                return [c.strip() for c in line.rstrip("\n").split("\t")]
    return []


# ----------------------------------------------------------------------
# preprocess
# ----------------------------------------------------------------------

def cmd_preprocess(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    paths = _paths(out_dir)

    if args.cbioportal:
        from src.services.cbioportal_fetcher import fetch_dataset

        fetched = fetch_dataset(args.cbioportal, out_dir / "cbioportal", progress_callback=_progress)
        maf, sample, patient = fetched.mutations_file, fetched.clinical_sample_file, fetched.clinical_patient_file
    else:
        maf, sample, patient = Path(args.mutations), Path(args.sample), Path(args.patient)

    sample_header, patient_header = _header(sample), _header(patient)
    sample_cols = [args.patient_id, args.sample_id]
    patient_cols = [args.patient_id]
    for col in args.clinical:
        if col in patient_header:
            patient_cols.append(col)
        elif col in sample_header:
            sample_cols.append(col)
        else:
            sys.exit(f"Column '{col}' not found in either clinical file.")

    selection = FileSelection(
        maf_columns=[args.maf_gene_col, args.maf_sample_col],
        sample_columns=sample_cols,
        patient_columns=patient_cols,
        patient_id_col=args.patient_id,
        sample_id_col=args.sample_id,
        maf_gene_col=args.maf_gene_col,
        maf_sample_col=args.maf_sample_col,
    )
    outcome_patient = [c for c in args.binary_outcome if c in patient_cols]
    outcome_sample = [c for c in args.binary_outcome if c in sample_cols]
    cfg = PreprocessingConfig(
        paths=paths,
        mutations_file=maf,
        clinical_sample_file=sample,
        clinical_patient_file=patient,
        selection=selection,
        pathway_value_strategy=args.strategy,
        coverage_min_fraction=args.coverage,
        convert_outcome_to_binary=bool(args.binary_outcome),
        outcome_positive_regex="__auto__",
        outcome_binary_columns_patient=outcome_patient,
        outcome_binary_columns_sample=outcome_sample,
    )
    from src.services.preprocessing_service import prepare_data

    result = prepare_data(cfg, _progress)

    combined = result["combined_df"]
    clinical = [c for c in combined.columns if c in set(sample_cols) | set(patient_cols)]
    print(f"\nCombinedDF: {result['combined_df_path']}")
    print(f"  patients={len(combined)}  variables={combined.shape[1]}  clinical={len(clinical)}  pathways={combined.shape[1] - len(clinical)}")
    print(combined.describe(include="all").T[["count", "min", "max"]].to_string())


# ----------------------------------------------------------------------
# discover
# ----------------------------------------------------------------------

def _tertiles(df: pd.DataFrame) -> pd.DataFrame:
    """Discretise every non-ID column with more than three levels into tertiles.

    Not a platform feature: the platform only offers equal-width binning of clinical
    columns during preprocessing. Used here for the Chi-square sensitivity analysis.
    """
    out = df.copy()
    for col in out.columns:
        numeric = pd.to_numeric(out[col], errors="coerce")
        if numeric.notna().mean() >= 0.9 and numeric.nunique() > 3:
            out[col] = pd.qcut(numeric.rank(method="first"), 3, labels=False)
    return out


def cmd_discover(args: argparse.Namespace) -> None:
    from src.services.discovery_service import run_discovery

    out_dir = Path(args.out)
    paths = _paths(out_dir)
    dataset = Path(args.dataset)

    if args.drop_columns or args.tertiles:
        sep = "\t" if dataset.suffix.lower() in {".tsv", ".txt"} else ","
        df = pd.read_csv(dataset, sep=sep, low_memory=False)
        df = df.drop(columns=[c for c in args.drop_columns if c in df.columns])
        if args.tertiles:
            df = _tertiles(df.set_index(df.columns[0])).reset_index()
        dataset = out_dir / "derived_dataset.tsv"
        df.to_csv(dataset, sep="\t", index=False)
        print(f"Derived dataset written to {dataset}")

    params = {"alpha": args.alpha, "stable": True, "max_k": args.max_k, "indep_test": args.indep_test}
    if args.algorithm == "fges":
        params = {"score": "sem_bic", "penalty_discount": args.penalty_discount}
    elif args.algorithm == "ges":
        params = {}
    elif args.algorithm == "fci":
        params = {"alpha": args.alpha, "indep_test": args.indep_test}

    result = run_discovery(
        DiscoveryRunConfig(dataset_path=dataset, algorithm_key=args.algorithm, params=params, paths=paths),
        progress_callback=_progress,
    )
    debug = json.loads(Path(result["run_debug_path"]).read_text())
    prep = json.loads((Path(result["output_dir"]) / "prep_debug.json").read_text())
    print(f"\nengine={result['engine_used']}  fallback_used={debug.get('fallback_used')}")
    print(f"variables used ({len(result['columns'])}): {result['columns']}")
    print(f"collinearity removed: {prep['collinearity']}")
    print(f"edges ({len(result['edges'])}) -> {result['edges_path']}")
    print(f"DOT -> {result['dot_path']}")


# ----------------------------------------------------------------------
# infer
# ----------------------------------------------------------------------

def _default_refuter_params(name: str) -> dict:
    return {p.key: p.default for p in REFUTER_SPECS.get(name, [])}


def cmd_infer(args: argparse.Namespace) -> None:
    from src.services.inference_service import _read_dataset, run_inference

    out_dir = Path(args.out)
    paths = _paths(out_dir)
    dataset = Path(args.dataset)
    columns = [c for c in _read_dataset(dataset).columns if str(c).upper() not in ID_COLUMNS]
    treatments = args.treatments or columns
    outcomes = args.outcomes or columns

    cfg = InferenceRunConfig(
        dataset_path=dataset,
        graph_path=Path(args.graph),
        estimate_method=args.method,
        estimate_params={},
        refuters=args.refuters,
        refuter_params={r: _default_refuter_params(r) for r in args.refuters},
        treatment_columns=treatments,
        outcome_columns=outcomes,
        all_pairs=True,
        paths=paths,
    )
    summary = run_inference(cfg, progress_callback=_progress if args.verbose else None)
    path = Path(summary["result_dir"]) / "summary.json"
    print(f"\nsummary -> {path}")
    _print_summary(summary, args.top)


# ----------------------------------------------------------------------
# summarise
# ----------------------------------------------------------------------

def _print_summary(summary: dict, top: int) -> None:
    pairs, skipped = summary["pairs"], summary["skipped"]
    nonzero = [p for p in pairs if p.get("estimate_value") not in (None, 0, 0.0)]
    reasons = pd.Series([s["reason"].split(":")[0] for s in skipped]).value_counts().to_dict()

    def n_passed(p):
        return sum(1 for r in p["refuters"] if r.get("passes") is True)

    n_refuters = max((len(p["refuters"]) for p in pairs), default=0)
    all_passed = [p for p in nonzero if n_passed(p) == n_refuters]
    print(f"pairs evaluated     : {len(pairs) + len(skipped)}")
    print(f"skipped             : {len(skipped)}  {reasons}")
    print(f"identified/estimated: {len(pairs)}")
    print(f"non-zero estimates  : {len(nonzero)}")
    print(f"non-zero passing {n_refuters}/{n_refuters} refuters: {len(all_passed)}")
    rows = sorted(nonzero, key=lambda p: abs(p["estimate_value"]), reverse=True)[:top]
    if rows:
        table = pd.DataFrame(
            [{"treatment": p["treatment"], "outcome": p["outcome"], "ATE": round(p["estimate_value"], 3),
              "refuters": f"{n_passed(p)}/{len(p['refuters'])}"} for p in rows]
        )
        print(f"\nLargest effects (top {top}):\n{table.to_string(index=False)}")


def cmd_summarise(args: argparse.Namespace) -> None:
    _print_summary(json.loads(Path(args.summary).read_text()), args.top)


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("preprocess")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--cbioportal", help="cBioPortal Datahub study id, e.g. brca_metabric")
    src.add_argument("--mutations", help="local MAF file (requires --sample and --patient)")
    p.add_argument("--sample")
    p.add_argument("--patient")
    p.add_argument("--clinical", nargs="+", required=True, help="clinical/sample columns to keep")
    p.add_argument("--binary-outcome", nargs="*", default=[], help="columns to convert to 0/1")
    p.add_argument("--strategy", default="coverage_dense", choices=["fisher_masked", "fisher_dense", "coverage_dense"])
    p.add_argument("--coverage", type=float, default=0.80)
    p.add_argument("--patient-id", default="PATIENT_ID")
    p.add_argument("--sample-id", default="SAMPLE_ID")
    p.add_argument("--maf-gene-col", default="Hugo_Symbol")
    p.add_argument("--maf-sample-col", default="Tumor_Sample_Barcode")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_preprocess)

    p = sub.add_parser("discover")
    p.add_argument("--dataset", required=True)
    p.add_argument("--algorithm", default="pc", choices=["pc", "fges", "ges", "fci"])
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--max-k", type=int, default=3)
    p.add_argument("--indep-test", default="fisherz", choices=["fisherz", "chisq", "gsq", "kci", "mv_fisherz"])
    p.add_argument("--penalty-discount", type=float, default=2.0)
    p.add_argument("--drop-columns", nargs="*", default=[])
    p.add_argument("--tertiles", action="store_true", help="discretise multi-level columns into tertiles first")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_discover)

    p = sub.add_parser("infer")
    p.add_argument("--dataset", required=True)
    p.add_argument("--graph", required=True, help="DOT or TETRAD edge file from 'discover'")
    p.add_argument("--method", default="backdoor.linear_regression")
    p.add_argument("--refuters", nargs="*", default=PAPER_REFUTERS)
    p.add_argument("--treatments", nargs="*", default=None, help="default: every non-ID column")
    p.add_argument("--outcomes", nargs="*", default=None, help="default: every non-ID column")
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_infer)

    p = sub.add_parser("summarise")
    p.add_argument("--summary", required=True)
    p.add_argument("--top", type=int, default=8)
    p.set_defaults(func=cmd_summarise)

    args = parser.parse_args()
    if getattr(args, "mutations", None) and not (args.sample and args.patient):
        parser.error("--mutations requires --sample and --patient")
    args.func(args)


if __name__ == "__main__":
    main()
