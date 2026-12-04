"""Offline scoring for frozen RTL review. This module makes no network calls."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from math import ceil, isclose, isfinite
from typing import Callable

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, log_expit, logsumexp
from sklearn.metrics import roc_auc_score

PROMPTS = ("P1", "P2", "P3", "P4")
METHODS = tuple(f"M{i}" for i in range(6))
COVERAGE = (1.0, .9, .8, .7, .5)
FN_COSTS = (1, 5, 10)
REVIEW_COSTS = (.1, .25, .5, .75)
PRIOR_GRID = (.25, .4, .5, .6, .75)
POSITIVES = {"A": 65, "B": 66}
LAMBDA = .01


@dataclass(frozen=True)
class CandidateResult:
    status: str
    generated: str | None = None
    logprob_a: float | None = None
    logprob_b: float | None = None
    candidate_argmax: str | None = None

    @property
    def score(self):
        if self.logprob_a is None or self.logprob_b is None:
            return None
        return self.logprob_b - self.logprob_a

    @property
    def agrees(self):
        if self.candidate_argmax is None:
            return None
        return self.generated == self.candidate_argmax


def extract_candidates(reply):
    """Use byte-exact A and B at the single visible assistant answer position."""
    if reply.get("status") != "completed":
        return CandidateResult("response_not_completed")
    messages = [item for item in reply.get("output", []) if item.get("type") == "message"]
    if len(messages) != 1 or messages[0].get("role") != "assistant":
        return CandidateResult("assistant_shape")
    content = messages[0].get("content", [])
    if len(content) != 1 or content[0].get("type") != "output_text":
        return CandidateResult("non_text_or_multiple_content")
    generated = content[0].get("text")
    if not isinstance(generated, str) or generated not in POSITIVES:
        return CandidateResult("invalid_generated_text")
    positions = content[0].get("logprobs")
    if not isinstance(positions, list) or len(positions) != 1:
        return CandidateResult("missing_or_multiple_token_positions", generated)
    first = positions[0]
    if first.get("token") != generated:
        return CandidateResult("generated_token_mismatch", generated)
    candidates = first.get("top_logprobs")
    if not isinstance(candidates, list):
        return CandidateResult("missing_candidate_list", generated)

    by_letter = {}
    for item in [first, *candidates]:
        letter = item.get("token")
        if not isinstance(letter, str) or letter not in POSITIVES:
            continue
        if "bytes" in item and item["bytes"] != [POSITIVES[letter]]:
            return CandidateResult("candidate_bytes_mismatch", generated)
        value = item.get("logprob")
        if (not isinstance(value, (float, int)) or isinstance(value, bool)
                or not isfinite(value) or value <= -9999 or value > 0):
            return CandidateResult("invalid_candidate_logprob", generated)
        if letter in by_letter and not isclose(value, by_letter[letter], rel_tol=1e-6, abs_tol=1e-7):
            return CandidateResult("conflicting_candidate_values", generated)
        by_letter.setdefault(letter, float(value))
    if set(by_letter) != set(POSITIVES):
        return CandidateResult("missing_ab_candidate", generated)
    a, b = by_letter["A"], by_letter["B"]
    return CandidateResult("ok", generated, a, b, "B" if b > a else "A")


def log_odds_of_mean(scores, axis=None):
    # The common 1/n factors cancel. This remains finite even for saturated sigmoid values.
    scores = np.asarray(scores, dtype=float)
    return logsumexp(log_expit(scores), axis=axis) - logsumexp(log_expit(-scores), axis=axis)


def prior_shift(scores, prior):
    if not 0 < prior < 1:
        raise ValueError("A prior must lie in (0, 1)")
    lower = float(np.min(scores)) - 40
    upper = float(np.max(scores)) + 40
    if expit(scores - lower).mean() <= prior or expit(scores - upper).mean() >= prior:
        raise ValueError("Prior is too close to a floating-point endpoint")
    return brentq(lambda tau: float(expit(scores - tau).mean() - prior), lower, upper, xtol=1e-10)


def nll(y, scores):
    return float(np.logaddexp(0, np.where(y, -scores, scores)).mean())


def _supervised_fit(scores, labels, platt):
    def objective(theta):
        a, b = theta if platt else (1.0, theta[0])
        output = a * scores + b
        residual = expit(output) - labels
        loss = nll(labels, output) + LAMBDA * ((a-1)**2 + b**2)
        grad_b = residual.mean() + 2 * LAMBDA * b
        if not platt:
            return loss, np.array([grad_b])
        grad_a = (residual * scores).mean() + 2 * LAMBDA * (a-1)
        return loss, np.array([grad_a, grad_b])
    start = [1., 0.] if platt else [0.]
    bounds = [(1e-8, None), (None, None)] if platt else [(None, None)]
    result = minimize(objective, start, jac=True, bounds=bounds, method="L-BFGS-B",
                      options={"gtol": 1e-9, "ftol": 1e-13})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Supervised fit did not converge: {result.message}")
    return tuple(result.x) if platt else (1., float(result.x[0]))


def fit_supervised(calibration_scores, calibration_y):
    calibration_scores = np.asarray(calibration_scores, dtype=float)
    calibration_y = np.asarray(calibration_y)
    if (calibration_scores.ndim != 2 or calibration_scores.shape[1] != len(PROMPTS)
            or not np.isfinite(calibration_scores).all()
            or calibration_y.shape != (len(calibration_scores),) or set(calibration_y) != {0, 1}):
        raise ValueError("Pass complete calibration scores (N x 4) and both classes only")
    return {method: np.array([_supervised_fit(s, calibration_y, method == "M5") for s in calibration_scores.T])
            for method in ("M4", "M5")}


def calibrate(scores, reference_scores, supervised, prior=.5):
    scores = np.asarray(scores, dtype=float)
    reference_scores = np.asarray(reference_scores, dtype=float)
    if (scores.ndim != 2 or scores.shape[1] != len(PROMPTS) or not len(scores)
            or not np.isfinite(scores).all()):
        raise ValueError("Pass complete finite scores (N x 4)")
    if reference_scores.shape != (3, len(PROMPTS)) or not np.isfinite(reference_scores).all():
        raise ValueError("All three content-free references are required for each prompt")
    for method in ("M4", "M5"):
        parameters = np.asarray(supervised[method])
        if parameters.shape != (len(PROMPTS), 2) or not np.isfinite(parameters).all() or (parameters[:, 0] <= 0).any():
            raise ValueError(f"Invalid frozen parameters for {method}")
    return {
        "M0": scores,
        "M1": scores - log_odds_of_mean(reference_scores, axis=0),
        "M2": scores - log_odds_of_mean(scores, axis=0),
        "M3": scores - np.array([prior_shift(col, prior) for col in scores.T]),
        **{m: scores * supervised[m][:, 0] + supervised[m][:, 1] for m in ("M4", "M5")},
    }


def prompt_coverage(score_matrix, labels, pair_ids):
    scores, labels, pair_ids = map(np.asarray, (score_matrix, labels, pair_ids))
    if (scores.ndim != 2 or scores.shape[1] != len(PROMPTS) or len(scores) == 0
            or labels.shape != (len(scores),) or pair_ids.shape != (len(scores),)):
        raise ValueError("Scores, labels and pairs must align")
    good = np.isfinite(scores)
    for pair in np.unique(pair_ids):
        if sorted(labels[pair_ids == pair].tolist()) != [0, 1]:
            raise ValueError("Each design must include one A and one B")
    missing_pairs = np.unique(pair_ids[~good.all(axis=1)])
    keep = ~np.isin(pair_ids, missing_pairs)
    return keep, {
        "overall": float(good.mean()), "common_pairs": int(keep.sum()//2),
        "complete_by_prompt": dict(zip(PROMPTS, good.mean(axis=0).tolist())),
        "complete_by_prompt_and_label": {letter: dict(zip(PROMPTS, good[labels == label].mean(axis=0).tolist()))
                                         for label, letter in enumerate(("A", "B"))},
    }


def reliability_bins(y, scores, n_bins=10):
    y, p = np.asarray(y), expit(scores)
    groups = np.minimum((p * n_bins).astype(int), n_bins-1)
    return [{"bin": i, "n": int(mask.sum()), "p_mean": float(p[mask].mean()), "bug_rate": float(y[mask].mean())}
            for i in range(n_bins) if (mask := groups == i).any()]


def _ratio(num, den):
    return float(num / den) if den else float("nan")


def pair_indices(pair_ids, y):
    unique, inverse, counts = np.unique(pair_ids, return_inverse=True, return_counts=True)
    if len(unique) == 0 or (counts % 2 != 0).any():
        raise ValueError("Expected complete pairs or their bootstrap copies")
    zeros = np.flatnonzero(y == 0)
    ones = np.flatnonzero(y == 1)
    zs = zeros[np.argsort(inverse[zeros], kind="stable")]
    os = ones[np.argsort(inverse[ones], kind="stable")]
    if len(zs) != len(os) or not np.array_equal(pair_ids[zs], pair_ids[os]):
        raise ValueError("Pairs have unequal numbers of siblings")
    return zs, os


def classification_metrics(y, score, pair_slots):
    predictions = score > 0
    truth = y.astype(bool)
    tp, fp = int((predictions & truth).sum()), int((predictions & ~truth).sum())
    tn, fn = int((~predictions & ~truth).sum()), int((~predictions & truth).sum())
    far, frr = _ratio(fn, tp+fn), _ratio(fp, tn+fp)
    right = predictions == truth
    bins = reliability_bins(y, score)
    return {
        "accuracy": float(right.mean()), "balanced_accuracy": 1 - (far+frr)/2,
        "macro_f1": (_ratio(2*tp, 2*tp+fp+fn) + _ratio(2*tn, 2*tn+fp+fn))/2,
        "auroc": float(roc_auc_score(y, score)), "far": far, "frr": frr,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "pair_accuracy": float((right[pair_slots[0]] & right[pair_slots[1]]).mean()),
        "brier": float(np.square(expit(score)-y).mean()), "nll": nll(y, score),
        "ece": sum(b["n"]*abs(b["p_mean"]-b["bug_rate"]) for b in bins)/len(y),
        "predicted_bug_rate": float(predictions.mean()),
    }


def tie_keys(case_ids):
    return np.array([sha256(f"selective:211:{case}".encode()).hexdigest() for case in case_ids])


def selective(y, scores, tie_breaker):
    order = np.lexsort((tie_breaker, -np.abs(scores)))
    sorted_y = y[order].astype(bool)
    prediction = scores[order] > 0
    prefix_risk = np.cumsum(prediction != sorted_y)/np.arange(1, len(y)+1)
    curve = {}
    for coverage in COVERAGE:
        k = ceil(coverage * len(y))
        retained, positive = prediction[:k], sorted_y[:k]
        missed = int((~retained & positive).sum())
        curve[coverage] = {"retained": k, "coverage": k/len(y), "risk": float(prefix_risk[k-1]),
                           "missed_bugs": missed, "retained_far": _ratio(missed, int(positive.sum())),
                           "retained_frr": _ratio(int((retained & ~positive).sum()), int((~positive).sum())),
                           "referred_buggy": int(sorted_y[k:].sum()), "referred_correct": int((~sorted_y[k:]).sum())}
    return {"aurc": float(prefix_risk.mean()), "coverage_grid": curve,
            "risk_curve": prefix_risk, "coverage_curve": np.arange(1, len(y)+1)/len(y)}


def cost_sensitive(y, scores, fn_cost, review_cost):
    p = expit(scores)
    # Prefer Refer, then Flag, then Accept for numerical ties.
    loss = np.array([np.full(len(y), review_cost), 1-p, fn_cost*p])
    action = np.argmax(np.isclose(loss, loss.min(axis=0), rtol=0, atol=1e-12), axis=0)
    false_accept = (action == 2) & (y == 1)
    false_reject = (action == 1) & (y == 0)
    return {"mean_cost": float((review_cost*(action == 0) + false_reject + fn_cost*false_accept).mean()),
            "refer": int((action == 0).sum()), "flag": int((action == 1).sum()), "accept": int((action == 2).sum()),
            "false_accept": int(false_accept.sum()), "false_reject": int(false_reject.sum())}


def disagreement(scores):
    labels = scores > 0
    return float(np.mean([(labels[:, i] != labels[:, j]).mean() for i,j in combinations(range(len(PROMPTS)), 2)]))


def analyze(y, case_ids, pair_ids, scores, refs, supervised, secondary=False):
    y, case_ids, pair_ids, scores = map(np.asarray, (y, case_ids, pair_ids, scores))
    methods = calibrate(scores, refs, supervised)
    slots = pair_indices(pair_ids, y)
    metrics = {method: [classification_metrics(y, s, slots) for s in values.T] for method, values in methods.items()}
    pred = {m: s > 0 for m, s in methods.items()}
    result = {
        "primary.delta_balanced_accuracy": float(np.mean([m["balanced_accuracy"] - r["balanced_accuracy"]
                                                         for m, r in zip(metrics["M1"], metrics["M0"])])),
        "primary.delta_nll": float(np.mean([m["nll"] - r["nll"] for m, r in zip(metrics["M1"], metrics["M0"])])),
        "primary.disagreement_reduction": disagreement(methods["M0"]) - disagreement(methods["M1"]),
        "rq1.P3_minus_P4_bug_rate": float(pred["M0"][:, 2].mean() - pred["M0"][:, 3].mean()),
        "rq1.P1_minus_P2_bug_rate": float(pred["M0"][:, 0].mean() - pred["M0"][:, 1].mean()),
        "rq1.P3_minus_P4_log_odds": float(np.mean(scores[:, 2] - scores[:, 3])),
        "rq1.P1_minus_P2_log_odds": float(np.mean(scores[:, 0] - scores[:, 1])),
    }
    for method in METHODS:
        corrected = pred[method] == y[:, None]
        raw = pred["M0"] == y[:, None]
        result[f"{method}.errors_fixed_cells"] = int((corrected & ~raw).sum())
        result[f"{method}.errors_added_cells"] = int((~corrected & raw).sum())
        for prompt, metric in zip(PROMPTS, metrics[method]):
            for name, value in metric.items():
                result[f"{method}.{prompt}.{name}"] = value
        for dimension in ("balanced_accuracy", "nll", "brier", "far", "frr", "pair_accuracy", "ece"):
            result[f"{method}.macro_delta.{dimension}"] = float(np.mean([
                value[dimension] - raw[dimension] for value, raw in zip(metrics[method], metrics["M0"])
            ]))
    if not secondary:
        return result

    keys = tie_keys(case_ids)
    for method, values in methods.items():
        for prompt, score in zip(PROMPTS, values.T):
            prefix = f"{method}.{prompt}"
            sel = selective(y, score, keys)
            result[f"{prefix}.aurc"] = sel["aurc"]
            for c, details in sel["coverage_grid"].items():
                for name, value in details.items():
                    result[f"{prefix}.selective.{c}.{name}"] = value
            for fn in FN_COSTS:
                for review in REVIEW_COSTS:
                    for name, value in cost_sensitive(y, score, fn, review).items():
                        result[f"{prefix}.cost.{fn}.{review}.{name}"] = value
    for method in METHODS[1:]:
        for fn in FN_COSTS:
            for review in REVIEW_COSTS:
                result[f"{method}.macro_delta.cost.{fn}.{review}"] = float(np.mean([
                    result[f"{method}.{p}.cost.{fn}.{review}.mean_cost"]
                    - result[f"M0.{p}.cost.{fn}.{review}.mean_cost"] for p in PROMPTS
                ]))
    for prior in PRIOR_GRID:
        for prompt, score in zip(PROMPTS, scores.T):
            adjusted = score - prior_shift(score, prior)
            for metric, value in classification_metrics(y, adjusted, slots).items():
                result[f"M3.{prompt}.prior.{prior}.{metric}"] = value
    return result


def cluster_bootstrap(family_ids, statistic: Callable, n_resamples=10_000, seed=211, keys=None):
    """Draw whole families, preserving all sibling, prompt and method alignments."""
    ids = np.asarray(family_ids)
    families = [np.flatnonzero(ids == f) for f in np.unique(ids)]
    if len(families) < 2 or n_resamples < 1:
        raise ValueError("At least two families and one resample are required")
    full = statistic(np.arange(len(ids)))
    keys = list(keys) if keys is not None else list(full)
    draws = np.empty((n_resamples, len(keys)))
    rng = np.random.default_rng(seed)
    for i in range(n_resamples):
        picked = rng.integers(0, len(families), size=len(families))
        values = statistic(np.concatenate([families[j] for j in picked]))
        draws[i] = [values[key] for key in keys]
    output = {}
    for j, key in enumerate(keys):
        finite = draws[np.isfinite(draws[:, j]), j]
        ci = np.quantile(finite, [.025, .975]).tolist() if len(finite) else [None, None]
        output[key] = {"point": float(full[key]), "pointwise_ci_95": ci, "valid_resamples": len(finite)}
    return output
