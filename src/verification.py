"""Compare reproduced outputs with the archived reference tables."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ATOL = 1e-12


def compare_value(actual, expected, label):
    if actual == expected:
        return
    if isinstance(actual, bool) or isinstance(expected, bool):
        raise ValueError(f"{label}: {actual!r} != {expected!r}")
    try:
        x, y = float(actual), float(expected)
    except (TypeError, ValueError):
        raise ValueError(f"{label}: {actual!r} != {expected!r}") from None
    if not math.isclose(x, y, rel_tol=0, abs_tol=ATOL):
        raise ValueError(f"{label}: {actual!r} != {expected!r}")


def compare_csv(actual, expected, *, subset=False):
    with actual.open(newline="", encoding="utf-8") as x, expected.open(newline="", encoding="utf-8") as y:
        ra, rb = csv.DictReader(x), csv.DictReader(y)
        if subset:
            if not set(ra.fieldnames) <= set(rb.fieldnames):
                raise ValueError(f"Missing columns in {expected}")
        elif ra.fieldnames != rb.fieldnames:
            raise ValueError(f"Headers differ for {actual.name}")
        for i, (a, b) in enumerate(zip(ra, rb, strict=True), 2):
            for k, v in a.items():
                compare_value(v, b[k], f"{actual.name}:{i} {k}")


def compare_json(actual, expected, context=""):
    if isinstance(actual, dict) and isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"{context}: object keys differ")
        for k in actual:
            compare_json(actual[k], expected[k], f"{context}.{k}")
    elif isinstance(actual, list) and isinstance(expected, list):
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare_json(a, b, f"{context}[{i}]")
    else:
        compare_value(actual, expected, context)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_paper(output):
    tables = output / "tables"
    expected = ROOT / "results" / "final_test"
    compare_csv(tables / "main_results.csv", expected / "macro_metrics.csv", subset=True)
    compare_csv(tables / "per_prompt_metrics.csv", expected / "per_prompt_metrics.csv")
    compare_csv(tables / "bootstrap_summary.csv", ROOT / "analysis/bootstrap/bootstrap_summary.csv")
    compare_csv(tables / "prior_sensitivity.csv", ROOT / "paper/prior_sensitivity.csv")
    archived = ROOT / "analysis/prompt_robustness/cc_threshold_diagnostics.csv"
    with (tables / "cc_thresholds.csv").open(newline="") as actual, archived.open(newline="") as reference:
        for a, b in zip(csv.DictReader(actual), csv.DictReader(reference), strict=True):
            for column in ("prompt", "cc_log_odds_cutoff", "correct_between", "buggy_between"):
                compare_value(a[column], b[column], f"threshold {a['prompt']} {column}")
            compare_value(a["q_cf"], b["cc_raw_probability_cutoff"], f"threshold {a['prompt']} q_cf")
    for name in ("methods.tex", "main_results.tex", "inference.tex"):
        if (tables / name).read_bytes() != (ROOT / "paper" / name).read_bytes():
            raise ValueError(f"Paper table drift: {name}")
    supplemental = read_json(tables / "supplemental_results.json")
    meta = read_json(expected / "metrics.json")
    common = meta["common_and_noncommon"]
    compare_value(supplemental["n_exact"], meta["exact_coverage"]["numerator"], "n_exact")
    compare_value(supplemental["n_attempts"], meta["exact_coverage"]["denominator"], "n_attempts")
    for method, key in (("M0", "raw_correct"), ("M1", "cc_correct")):
        observed = meta["primary_and_supplemental"]["supplemental_all_exact_candidates"]
        compare_value(supplemental[key], observed[method]["pooled_accuracy"]["numerator"], key)
    for method, key in (("M0", "raw"), ("M1", "cc")):
        calibration = read_json(ROOT / "results/supervised_calibration/metrics.json")
        by_prompt = calibration["in_sample_m0_to_m5"][method]["by_prompt"]
        observed = sum(p["nll"]["value"] for p in by_prompt.values()) / len(by_prompt)
        compare_value(supplemental["calibration_cohort_nll"][key], observed, f"{method}.calibration_nll")
    n = common["common"]["queries"]
    compare_value(supplemental["cc_rtls_in_full_agreement"] * 4, n, "complete CC prompt agreement")
    print("Paper tables, per-prompt scores, and interval estimates match frozen references.")


def verify_extended(output):
    references = {
        "bootstrap": ("bootstrap_summary", "bootstrap_draws", "bootstrap_family_multiplicities"),
        "prompt_robustness": ("prompt_pair_disagreement", "cc_threshold_diagnostics"),
        "prior_sensitivity": ("prior_sensitivity_per_prompt",),
        "probability_reliability": ("reliability_bins",),
        "selective_prediction": ("selective_grid_macro", "selective_grid_per_prompt", "risk_coverage_full_curves"),
        "economic_decision": ("cost_grid_macro", "cost_grid_per_prompt"),
        "../results/final_test": ("macro_metrics", "per_prompt_metrics"),
    }
    for directory, names in references.items():
        for name in names:
            csv_name = name + ".csv"
            compare_csv(output / csv_name, ROOT / "analysis" / directory / csv_name)
    json_name = "frozen_secondary_points.json"
    compare_json(read_json(output / json_name), read_json(ROOT / "results/final_test" / json_name), json_name)
    print("Extended results, including every stored bootstrap draw and cost grid row, match archived references.")
