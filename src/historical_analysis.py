"""Verify the pilot, supervised cohort, and supplemental score comparisons."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from calibration import PROMPTS, calibrate, classification_metrics, log_odds_of_mean, pair_indices
from report_analysis import complete_case_matrix, load_inputs, raw_score, read_csv, write_json
from verification import ROOT, compare_value, read_json

ARCHIVED = ROOT / "results"


def stage_common(stage, refs, coefficients, archived_key):
    truth, pairs, families, data = complete_case_matrix(read_csv(stage + "_scores.csv"))
    methods = calibrate(data, refs, coefficients)
    slots = pair_indices(pairs, truth)
    archived = read_json(ARCHIVED / stage / "metrics.json")[archived_key]
    report = {"complete_pairs": len(set(pairs)), "families": len(set(families)), "n": data.size, "methods": {}}
    for method, points in methods.items():
        if method not in archived:
            continue
        n_correct = int(((points > 0) == truth[:, None]).sum())
        compare_value(n_correct, archived[method]["pooled_accuracy"]["numerator"], f"{stage}.{method}.correct")
        compare_value(data.size, archived[method]["pooled_accuracy"]["denominator"], f"{stage}.{method}.n")
        per_prompt = {}
        for j, p in enumerate(PROMPTS):
            metrics = classification_metrics(truth, points[:, j], slots)
            for key, log_key in (("accuracy", "accuracy"), ("brier", "brier_score"), ("nll", "nll")):
                compare_value(metrics[key], archived[method]["by_prompt"][p][log_key]["value"], f"{stage}.{method}.{p}.{key}")
            per_prompt[p] = metrics
        report["methods"][method] = {"correct": n_correct, "per_prompt": per_prompt}
    return report


def final_missing(final, refs, coefficients, pairs, common_truth, common_points):
    archive = read_json(ARCHIVED / "final_test/metrics.json")
    seen = [r for r in final if r["candidate_extraction_status"] == "ok"]
    by_scope = archive["primary_and_supplemental"]["supplemental_all_exact_candidates"]
    cutoffs = log_odds_of_mean(refs, axis=0)
    primary = set(pairs)
    raw_by_cohort = Counter()
    final_probabilities = defaultdict(list)
    for row in seen:
        d = raw_score(row)
        y = row["true_label"] == "B"
        idx = PROMPTS.index(row["prompt_id"])
        subset = "common" if row["pair_id"] in primary else "noncommon"
        raw_by_cohort[subset, "n"] += 1
        raw_by_cohort[subset, "correct"] += int((d > 0) == y)
        final_probabilities["M0"].append((d, y))
        final_probabilities["M1"].append((d - cutoffs[idx], y))
        for method in ("M4", "M5"):
            a, b = coefficients[method][idx]
            final_probabilities[method].append((a * d + b, y))

    report = {"all_exact": {}, "by_completeness": {}, "prompt_disagreement": {}}
    for method, values in final_probabilities.items():
        correct = sum(int((s > 0) == y) for s, y in values)
        compare_value(correct, by_scope[method]["pooled_accuracy"]["numerator"], f"{method}.all_exact.correct")
        compare_value(len(values), by_scope[method]["pooled_accuracy"]["denominator"], f"{method}.all_exact.n")
        report["all_exact"][method] = {"correct": correct, "n": len(values)}
    for subset in ("common", "noncommon"):
        correctness = archive["common_and_noncommon"][subset]["raw_accuracy_among_exact"]
        for k, field in (("n", "denominator"), ("correct", "numerator")):
            compare_value(raw_by_cohort[subset, k], correctness[field], f"{subset}.{k}")
        report["by_completeness"][subset] = {k: raw_by_cohort[subset, k] for k in ("n", "correct")}
    for method, values in common_points.items():
        if method in ("M0", "M1"):
            pred = values > 0
            discordance = sum(int((pred[:, a] != pred[:, b]).sum()) for a, b in combinations(range(len(PROMPTS)), 2))
            n = len(list(combinations(range(len(PROMPTS)), 2))) * len(common_truth)
            compare_value(discordance / n, archive["m0_m1_cross_prompt_disagreement"][method], f"{method}.disagreement")
            report["prompt_disagreement"][method] = {"discordant": discordance, "n": n}

    report["missing_candidate_statuses"] = dict(Counter(
        r["candidate_extraction_status"] for r in final if r["candidate_extraction_status"] != "ok"))
    return report


def reproduce(output):
    protocol, coefficients, refs, final, y, pairs, _, scores, _, _, _ = load_inputs()
    points = calibrate(scores, refs, coefficients, prior=protocol["prior_m3"])
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "pilot.json", stage_common("pilot", refs, coefficients, "joint_calibration"))
    write_json(output / "supervised_calibration.json", stage_common(
        "supervised_calibration", refs, coefficients, "in_sample_m0_to_m5"))
    write_json(output / "missing_candidate_sensitivity.json", final_missing(
        final, refs, coefficients, pairs, y, points))
    print("Pilot, supervised cohort, and final-test missing-candidate results match archived records.")
