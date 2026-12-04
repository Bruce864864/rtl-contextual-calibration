"""Rebuild the handoff's extended point estimates and paired bootstrap tables."""
from collections import defaultdict
import platform

import numpy as np
import scipy
import sklearn
from scipy.special import expit

from calibration import (
    COVERAGE, FN_COSTS, METHODS, PRIOR_GRID, PROMPTS, REVIEW_COSTS, analyze, calibrate,
    classification_metrics, cost_sensitive, disagreement, log_odds_of_mean, pair_indices,
    prior_shift, reliability_bins, selective, tie_keys,
)
from report_analysis import (
    ENDPOINTS, PROMPT_PAIRS, family_bootstrap, load_inputs, write_csv, write_json,
)


def method_metrics(y, scores, methods, slots, tie_breaker, output):
    prompt_metrics, macro_metrics = [], []
    pairs, curves, calibration_bins = [], [], []
    risks, costs = defaultdict(list), defaultdict(list)
    raw_correct = ((scores > 0) == y[:, None])
    for method, adjusted in methods.items():
        metrics = []
        for j, prompt in enumerate(PROMPTS):
            values = adjusted[:, j]
            final = classification_metrics(y, values, slots)
            metrics.append(final)
            prompt_metrics.append(dict(method=method, prompt=prompt, n=len(y), **final))
            calibration_bins.extend(dict(method=method, prompt=prompt, **row)
                                    for row in reliability_bins(y, values))
            selection = selective(y, values, tie_breaker)
            for coverage, result in selection["coverage_grid"].items():
                risks[method, coverage].append(dict(method=method, prompt=prompt, target_coverage=coverage,
                                                      aurc=selection["aurc"], **result))
            for size, (coverage, risk) in enumerate(zip(selection["coverage_curve"], selection["risk_curve"]), 1):
                curves.append(dict(method=method, prompt=prompt, retained=size,
                                   coverage=float(coverage), risk=float(risk)))
            for fn in FN_COSTS:
                for review in REVIEW_COSTS:
                    costs[method, fn, review].append(dict(method=method, prompt=prompt, fn_cost=fn,
                                                          fp_cost=1, review_cost=review,
                                                          **cost_sensitive(y, values, fn, review)))
        adjusted_correct = (adjusted > 0) == y[:, None]
        summary = {
            key: (sum(r[key] for r in metrics) if key in ("tp", "tn", "fp", "fn")
                  else float(np.mean([r[key] for r in metrics])))
            for key in metrics[0]
        }
        macro_metrics.append(dict(method=method, n_cells=scores.size, **summary,
                                  disagreement=disagreement(adjusted),
                                  fixed=int((adjusted_correct & ~raw_correct).sum()),
                                  added=int((~adjusted_correct & raw_correct).sum())))
        for a, b in PROMPT_PAIRS:
            pairs.append(dict(method=method, prompt_a=PROMPTS[a], prompt_b=PROMPTS[b], n=len(y),
                              disagreement_count=int(((adjusted[:, a] > 0) != (adjusted[:, b] > 0)).sum()),
                              mean_score_difference=float((adjusted[:, a] - adjusted[:, b]).mean())))
    write_csv(output / "per_prompt_metrics.csv", prompt_metrics)
    write_csv(output / "macro_metrics.csv", macro_metrics)
    write_csv(output / "reliability_bins.csv", calibration_bins)
    write_csv(output / "risk_coverage_full_curves.csv", curves)
    write_csv(output / "prompt_pair_disagreement.csv", pairs)
    # The archive stores per-prompt rows in prompt-major order within each method.
    write_csv(output / "cost_grid_per_prompt.csv",
              [costs[m, fn, review][j] for m in METHODS for j in range(len(PROMPTS))
               for fn in FN_COSTS for review in REVIEW_COSTS])
    write_csv(output / "selective_grid_per_prompt.csv",
              [risks[m, coverage][j] for m in METHODS for j in range(len(PROMPTS)) for coverage in COVERAGE])
    summary_cost = []
    for (m, fn, rev), rows in costs.items():
        summary_cost.append(dict(method=m, fn_cost=fn, fp_cost=1, review_cost=rev,
                                 mean_cost=float(np.mean([r["mean_cost"] for r in rows])),
                                 **{k: sum(r[k] for r in rows)
                                    for k in ("refer", "flag", "accept", "false_accept", "false_reject")}))
    write_csv(output / "cost_grid_macro.csv", summary_cost)
    summary_risk = []
    for (m, target), rows in risks.items():
        summary_risk.append(dict(
            method=m, target_coverage=target, actual_coverage=float(np.mean([r["coverage"] for r in rows])),
            retained=sum(r["retained"] for r in rows), risk=float(np.mean([r["risk"] for r in rows])),
            false_accept=sum(r["missed_bugs"] for r in rows),
            false_reject=sum(round(r["risk"] * r["retained"]) - r["missed_bugs"] for r in rows),
            aurc=float(np.mean([r["aurc"] for r in rows])),
            referred_buggy=sum(r["referred_buggy"] for r in rows),
            referred_correct=sum(r["referred_correct"] for r in rows),
        ))
    write_csv(output / "selective_grid_macro.csv", summary_risk)
    return macro_metrics


def prior_and_thresholds(y, scores, refs, slots, output):
    thresholds = []
    for j, prompt in enumerate(PROMPTS):
        column = scores[:, j]
        cutoff = float(log_odds_of_mean(refs[:, j]))
        between = (column > 0) & (column <= cutoff)
        thresholds.append(dict(
            prompt=prompt, cc_log_odds_cutoff=cutoff, cc_raw_probability_cutoff=float(expit(cutoff)),
            correct_between=int((between & ~y).sum()), buggy_between=int((between & y).sum()),
            buggy_above_cc=int(((column > cutoff) & y).sum()),
            buggy_at_or_below_raw=int(((column <= 0) & y).sum()),
        ))
    write_csv(output / "cc_threshold_diagnostics.csv", thresholds)
    prior_metrics = []
    for prior in PRIOR_GRID:
        for prompt, column in zip(PROMPTS, scores.T, strict=True):
            tau = prior_shift(column, prior)
            prior_metrics.append(dict(prior=prior, prompt=prompt, tau=tau,
                                      **classification_metrics(y, column - tau, slots)))
    write_csv(output / "prior_sensitivity_per_prompt.csv", prior_metrics)


def write_bootstrap(output, protocol, y, families, scores, methods, macro):
    replicates = protocol["bootstrap"]["replicates"]
    seed = protocol["bootstrap"]["seed"]
    cluster_names, counts, samples = family_bootstrap(
        y, families, scores, methods, replicates, seed, protocol["prior_m3"],
    )
    summary = []
    baseline = macro[0]
    columns = {"replicate": np.arange(1, replicates + 1)}
    for point in macro:
        method = point["method"]
        differences = [point[k] - baseline[k] for k in ("accuracy", "brier", "nll")]
        differences.append(baseline["disagreement"] - point["disagreement"])
        for j, endpoint in enumerate(ENDPOINTS):
            draws = samples[method][:, j]
            low, high = np.quantile(draws, [0.025, 0.975])
            summary.append(dict(method=method, metric=endpoint, point=differences[j],
                                ci_low=float(low), ci_high=float(high), valid_resamples=replicates))
            columns[f"{method}.{endpoint}"] = draws
    write_csv(output / "bootstrap_summary.csv", summary)
    write_csv(output / "bootstrap_draws.csv",
              [dict(zip(columns, row, strict=True)) for row in zip(*columns.values(), strict=True)])
    write_csv(output / "bootstrap_family_multiplicities.csv", [
        {"replicate": i + 1, **dict(zip(cluster_names, map(int, row), strict=True))}
        for i, row in enumerate(counts)
    ])
    write_json(output / "analysis_metadata.json", {
        "source": "data/processed/final_test_scores.csv", "n_cases": len(y), "families": len(cluster_names),
        "n_draws": replicates, "seed": seed, "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "bootstrap": "Paired whole-family sampling with per-draw target-batch offsets for M2 and M3.",
        "intervals": "Pointwise percentile intervals without multiplicity adjustment.",
    })


def reproduce(output):
    protocol, supervised, refs, _, y, pairs, families, scores, cases, _, _ = load_inputs()
    methods = calibrate(scores, refs, supervised, prior=protocol["prior_m3"])
    slots = pair_indices(pairs, y)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "frozen_secondary_points.json",
               analyze(y, cases, pairs, scores, refs, supervised, secondary=True))
    macro = method_metrics(y, scores, methods, slots, tie_keys(cases), output)
    prior_and_thresholds(y, scores, refs, slots, output)
    write_bootstrap(output, protocol, y, families, scores, methods, macro)
    print("Recomputed per-prompt, prior, reliability, selective prediction, cost and bootstrap tables.")
