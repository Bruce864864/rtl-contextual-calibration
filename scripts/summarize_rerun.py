"""Score a completed optional API stage without modifying the original research record."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RERUN = ROOT / ".research-local/rerun"
sys.path.insert(0, str(ROOT / "src"))

from calibration import (
    PROMPTS, calibrate, classification_metrics, disagreement, extract_candidates, fit_supervised, pair_indices,
)
from report_analysis import complete_case_matrix, read_csv


def reply_for(stage, request_id):
    stem = RERUN / stage / request_id
    receipt = json.loads(stem.with_suffix(".receipt.json").read_text())
    if receipt["http_status"] == 200:
        return extract_candidates(json.loads(stem.with_suffix(".json").read_text()))
    return None


def reference_scores():
    by_name = {}
    for row in read_csv("content_free_scores.csv"):
        result = reply_for("pilot", row["request_id"])
        if result is None or result.status != "ok":
            raise ValueError(f"Required exact reference missing: {row['request_id']}")
        by_name[row["content_free_type"], row["prompt_id"]] = result.score
    return np.array([[by_name[ref, p] for p in PROMPTS] for ref in ("cf_na", "cf_empty", "cf_mask")])


def write_once(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def summarize(stage):
    directory = RERUN / stage
    if not (directory / "complete.json").is_file():
        raise ValueError(f"Complete the stage before scoring: {stage}")
    refs = reference_scores()
    rows = []
    for row in read_csv(stage + "_scores.csv"):
        result = reply_for(stage, row["request_id"])
        status = result.status if result is not None else "http_error"
        rows.append({k: row[k] for k in ("request_id", "case_id", "pair_id", "family_id", "prompt_id", "true_label")} | {
            "candidate_extraction_status": status,
            "logprob_A": result.logprob_a if result is not None and status == "ok" else None,
            "logprob_B": result.logprob_b if result is not None and status == "ok" else None,
        })
    y, pairs, families, scores = complete_case_matrix(rows)
    if stage == "pilot":
        identity = np.column_stack((np.ones(len(PROMPTS)), np.zeros(len(PROMPTS))))
        coefficients = {"M4": identity, "M5": identity}
    elif stage == "supervised_calibration":
        coefficients = fit_supervised(scores, y)
    else:
        frozen = RERUN / "supervised_calibration/frozen_parameters.json"
        coefficients = {k: np.array(v) for k, v in json.loads(frozen.read_text()).items()}

    methods = calibrate(scores, refs, coefficients)
    slots = pair_indices(pairs, y)
    metrics = {}
    for method, values in methods.items():
        if stage == "pilot" and method in {"M4", "M5"}:
            continue
        metrics[method] = {
            "prompts": {p: classification_metrics(y, values[:, j], slots) for j, p in enumerate(PROMPTS)},
            "disagreement": disagreement(values),
        }
    summary = {
        "submitted_rtl_queries": len(rows), "candidate_status_counts": dict(Counter(
            row["candidate_extraction_status"] for row in rows)),
        "common_pairs": len(set(pairs)), "common_families": len(set(families)),
        "metrics": metrics,
    }
    write_once(directory / "metrics.json", summary)
    if stage == "supervised_calibration":
        write_once(directory / "frozen_parameters.json", {k: v.tolist() for k, v in coefficients.items()})
    print(f"Scored {stage} with {summary['common_pairs']} complete pairs. Results stay in .research-local.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("pilot", "supervised_calibration", "final_test"))
    args = parser.parse_args()
    summarize(args.stage)


if __name__ == "__main__":
    main()
