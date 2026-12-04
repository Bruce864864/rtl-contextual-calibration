"""Reproduce the paper tables, figure, and estimates offline from stored token scores."""
import csv
import json
import os
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import expit

from calibration import (
    METHODS, PROMPTS, PRIOR_GRID, calibrate, classification_metrics, disagreement,
    fit_supervised, log_odds_of_mean, nll, pair_indices, prior_shift,
)

from paper_figures import plot_log_odds

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
CONFIGS = ROOT / "configs"
NAMES = ("Raw", "Original CC", "Batch calibration", "Prior matching",
         "Intercept", "Regularized Platt")
ENDPOINTS = ("accuracy_delta", "brier_delta", "nll_delta", "disagreement_reduction")
PROMPT_PAIRS = tuple(combinations(range(len(PROMPTS)), 2))


def read_csv(name):
    with (DATA / name).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def raw_score(row):
    return float(row["logprob_B"]) - float(row["logprob_A"])


def complete_case_matrix(rows, *, include_case_ids=False):
    """The two siblings must both have exact scores at every prompt."""
    by_pair = defaultdict(list)
    seen = set()
    for row in rows:
        cell = (row["case_id"], row["prompt_id"])
        if cell in seen:
            raise ValueError(f"Duplicate case/prompt cell: {cell}")
        seen.add(cell)
        by_pair[row["pair_id"]].append(row)
    retained = {}
    for pair, cells in by_pair.items():
        if len(cells) != 2 * len(PROMPTS):
            raise ValueError(f"Missing attempted slot for pair {pair}")
        if any(cell["candidate_extraction_status"] != "ok" for cell in cells):
            continue
        by_label = defaultdict(dict)
        for cell in cells:
            by_label[cell["true_label"]][cell["prompt_id"]] = cell
        if set(by_label) != {"A", "B"} or any(set(x) != set(PROMPTS) for x in by_label.values()):
            raise ValueError(f"Incomplete sibling/prompt roster for pair {pair}")
        for label, prompt_cells in by_label.items():
            ids = {(r["case_id"], r["family_id"]) for r in prompt_cells.values()}
            if len(ids) != 1:
                raise ValueError(f"Inconsistent case or family identifier for pair {pair}")
            (case, family), = ids
            retained[case] = (label, pair, family, [raw_score(prompt_cells[p]) for p in PROMPTS])
    ordered = [retained[case] for case in sorted(retained)]
    labels, pairs, families, scores = zip(*ordered)
    result = np.array(labels) == "B", np.array(pairs), np.array(families), np.array(scores)
    return (*result, np.array(sorted(retained))) if include_case_ids else result


def family_bootstrap(y, families, scores, methods, replicates, seed, prior):
    """Use within-family weights, equivalent to copying all rows of each sampled family."""
    unique_families, inverse = np.unique(families, return_inverse=True)
    n_families = len(unique_families)
    rng = np.random.default_rng(seed)
    selected = rng.integers(0, n_families, size=(replicates, n_families))
    counts = np.column_stack([(selected == j).sum(axis=1) for j in range(n_families)])
    raw = scores[None, :, :]
    truth = y[None, :, None]
    samples = {m: np.empty((replicates, len(ENDPOINTS))) for m in METHODS}

    for start in range(0, replicates, 256):
        stop = min(start + 256, replicates)
        weights = counts[start:stop, inverse]
        totals = weights.sum(axis=1)

        def statistics(calibrated):
            pred = calibrated > 0
            outcome = np.stack((pred == truth, (expit(calibrated) - truth) ** 2,
                                np.logaddexp(0, np.where(truth, -calibrated, calibrated))), axis=-1)
            means = (weights[..., None] * outcome.mean(axis=2)).sum(axis=1)
            dis = np.mean([pred[:, :, j] != pred[:, :, k] for j, k in PROMPT_PAIRS], axis=0)
            negative_disagreement = -(weights * dis).sum(axis=1)
            return np.column_stack((means, negative_disagreement)) / totals[:, None]

        # Recompute the two target-batch shifts with the replicate's sampling weights.
        batch_shift = np.log((weights @ expit(scores)) / (weights @ expit(-scores)))
        low = np.full(batch_shift.shape, scores.min() - 40)
        high = np.full(batch_shift.shape, scores.max() + 40)
        for _ in range(60):
            mid = (low + high) / 2
            mean = (weights[..., None] * expit(raw - mid[:, None, :])).sum(axis=1) / totals[:, None]
            low = np.where(mean > prior, mid, low)
            high = np.where(mean > prior, high, mid)
        prior_shift_batch = (low + high) / 2
        replicate_scores = {m: values[None, :, :] for m, values in methods.items()}
        replicate_scores["M2"] = raw - batch_shift[:, None, :]
        replicate_scores["M3"] = raw - prior_shift_batch[:, None, :]
        baseline = statistics(raw)
        for method, values in replicate_scores.items():
            samples[method][start:stop] = statistics(values) - baseline
    return unique_families, counts, samples


def paper_tables(directory, metrics, intervals):
    def table(caption, label, columns, header, rows):
        return "\n".join((
            r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}",
            rf"\label{{{label}}}", rf"\begin{{tabular}}{{{columns}}}", r"\toprule",
            header + r" \\", r"\midrule", *(row + r" \\" for row in rows), r"\bottomrule",
            r"\end{tabular}", r"\end{table}", "",
        ))

    rows = []
    for row, name in zip(metrics, NAMES, strict=True):
        acc, brier, loss = (f"{row['accuracy'] * 100:.2f}", f"{row['brier']:.5f}", f"{row['nll']:.5f}")
        if row["method"] == "M1":
            acc, brier = rf"\textbf{{{acc}}}", rf"\textbf{{{brier}}}"
        if row["method"] == "M3":
            loss = rf"\textbf{{{loss}}}"
        rows.append(f"{name} & {acc} & {row['fp']} & {row['fn']} & {brier} & {loss}")
    main = table(
        r"Final-test results on 472 case--prompt evaluations. Error counts are pooled and"
        r" scores are averaged across prompts. Bold marks the best observed value for"
        r" accuracy, Brier, and NLL.",
        "tab:main", "lrrrrr",
        r"Method & Acc. (\%) & False rejections & False acceptances & Brier & NLL", rows,
    )
    (directory / "main_results.tex").write_text(main, encoding="utf-8")

    labels = ("Balanced accuracy (pp)", "Brier score", "NLL", "Disagreement (pp)")
    rows = []
    for label, row in zip(labels, [r for r in intervals if r["method"] == "M1"], strict=True):
        factor, digits = (100, 2) if "(pp)" in label else (1, 5)
        point, low, high = (f"{row[k]*factor:+.{digits}f}" for k in ("point", "ci_low", "ci_high"))
        comparison = "Raw $-$ CC" if label.startswith("Disagreement") else "CC $-$ Raw"
        status = "Supplementary" if label == "Brier score" else "Primary"
        rows.append(f"{label} & {comparison} & {status} & ${point}$ & $[{low},\\,{high}]$")
    infer = table(
        r"Paired effects. Intervals are pointwise 95\% family-bootstrap intervals without"
        r" multiplicity adjustment. Percentage-point changes are in pp.",
        "tab:inference", "lllrr", r"Endpoint & Contrast & Status & Estimate & 95\% CI", rows,
    )
    (directory / "inference.tex").write_text(infer, encoding="utf-8")

    spec = json.loads((CONFIGS / "method_table.json").read_text())
    methods = table(
        "Score transformations and the additional information required for each.",
        "tab:methods", "lll", "Method & Score $s$ & Additional information",
        [f"{m['name']} & {m['score_latex']} & {m['information']}" for m in spec],
    ).replace(r"\begin{table}[t]", r"\begin{table}[b]", 1)
    (directory / "methods.tex").write_text(methods.replace(r" \\", r"\\"), encoding="utf-8")



def plot_prior(directory, rows):
    # The temporary Matplotlib cache keeps the analysis usable on read-only home directories.
    with TemporaryDirectory() as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        from matplotlib import pyplot as plt
        plt.rcParams.update({"font.family": "serif", "font.size": 10, "pdf.fonttype": 42})
        x = [100 * row["assumed_buggy_prevalence"] for row in rows]
        y = [100 * row["accuracy"] for row in rows]
        fig, ax = plt.subplots(figsize=(4.8, 2.2), layout="constrained")
        ax.axvline(50, color="0.60", linewidth=0.9, linestyle="--")
        ax.plot(x, y, "o-", color="0.12", linewidth=1.2, markersize=4)
        ax.set(xlabel="Assumed buggy prevalence (%)", ylabel="Accuracy (%)",
               xlim=(22.5, 77.5), ylim=(70, 101), xticks=x, yticks=(70, 80, 90, 100))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.88", linewidth=0.6)
        ax.set_axisbelow(True)
        fig.savefig(directory / "prior_sensitivity.pdf", metadata={"CreationDate": None})
        plt.close(fig)


def load_inputs():
    protocol = json.loads((CONFIGS / "frozen_analysis_protocol.json").read_text())
    frozen = json.loads((CONFIGS / "frozen_supervised_calibration_parameters.json").read_text())
    coefficients = {
        m: np.array([[frozen["parameters"][m][p][k] for k in ("a", "b")] for p in PROMPTS])
        for m in ("M4", "M5")
    }
    reference_rows = read_csv("content_free_scores.csv")
    reference_lookup = {(r["content_free_type"], r["prompt_id"]): raw_score(r) for r in reference_rows}
    refs = np.array([[reference_lookup[key, p] for p in PROMPTS]
                     for key in ("cf_na", "cf_empty", "cf_mask")])
    final = read_csv("final_test_scores.csv")
    y, pairs, families, scores, cases = complete_case_matrix(final, include_case_ids=True)
    cal_y, _, _, cal_scores = complete_case_matrix(read_csv("supervised_calibration_scores.csv"))
    refit = fit_supervised(cal_scores, cal_y)
    for method in coefficients:
        np.testing.assert_allclose(refit[method], coefficients[method], atol=1e-7, rtol=1e-7)
    return protocol, coefficients, refs, final, y, pairs, families, scores, cases, cal_y, cal_scores


def reproduce(output):
    protocol, coefficients, refs, final, y, pairs, families, scores, _, cal_y, cal_scores = load_inputs()
    calibration_nll = {
        "raw": nll(cal_y[:, None], cal_scores),
        "cc": nll(cal_y[:, None], cal_scores - log_odds_of_mean(refs, axis=0)),
    }
    prior = protocol["prior_m3"]
    methods = calibrate(scores, refs, coefficients, prior=prior)
    slots = pair_indices(pairs, y)
    by_prompt, metrics = [], []
    for method, transformed in methods.items():
        prompt_metrics = [classification_metrics(y, s, slots) for s in transformed.T]
        by_prompt.extend(dict(method=method, prompt=p, n=len(y), **vals)
                         for p, vals in zip(PROMPTS, prompt_metrics, strict=True))
        metrics.append(dict(
            method=method, n_cells=scores.size, disagreement=disagreement(transformed),
            **{k: (sum(row[k] for row in prompt_metrics) if k in ("tp", "tn", "fp", "fn")
                   else float(np.mean([row[k] for row in prompt_metrics])))
               for k in prompt_metrics[0]},
        ))

    cc_cutoffs = log_odds_of_mean(refs, axis=0)
    q_cf = expit(cc_cutoffs)
    flips = (methods["M0"] > 0) & (methods["M1"] <= 0)
    threshold_rows = [
        dict(prompt=p, q_cf=float(q), cc_log_odds_cutoff=float(cc_cutoffs[j]), correct_between=int((flips[:, j] & ~y).sum()),
             buggy_between=int((flips[:, j] & y).sum()))
        for j, (p, q) in enumerate(zip(PROMPTS, q_cf, strict=True))
    ]
    exact = [r for r in final if r["candidate_extraction_status"] == "ok"]
    supplemental = {
        "n_exact": len(exact),
        "n_success": sum(r["http_status"] == "200" for r in final),
        "n_attempts": len(final),
        "raw_correct": sum(bool(raw_score(r) > 0) == (r["true_label"] == "B") for r in exact),
        "cc_correct": sum(bool(raw_score(r) > log_odds_of_mean(refs[:, PROMPTS.index(r["prompt_id"])]))
                          == (r["true_label"] == "B") for r in exact),
    }
    raw, cc = methods["M0"] > 0, methods["M1"] > 0
    supplemental["raw_prompt_disagreements"] = sum(int((raw[:, j] != raw[:, k]).sum())
                                                    for j, k in PROMPT_PAIRS)
    supplemental["cc_rtls_in_full_agreement"] = int((cc == cc[:, :1]).all(axis=1).sum())
    supplemental["calibration_cohort_nll"] = calibration_nll

    prior_rows = []
    assert tuple(protocol["predeclared_prior_sensitivity"]) == PRIOR_GRID
    for assumed in PRIOR_GRID:
        shifted = scores - np.array([prior_shift(col, assumed) for col in scores.T])
        correct = int(((shifted > 0) == y[:, None]).sum())
        prior_rows.append(dict(assumed_buggy_prevalence=assumed, true_buggy_prevalence=float(y.mean()),
                               correct=correct, n=scores.size, accuracy=correct / scores.size))
    n_boot = protocol["bootstrap"]["replicates"]
    _, _, samples = family_bootstrap(y, families, scores, methods, n_boot, protocol["bootstrap"]["seed"], prior)
    intervals = {m: np.quantile(values, [0.025, 0.975], axis=0).T for m, values in samples.items()}
    bootstrap_rows = []
    base = metrics[0]
    for row in metrics:
        method = row["method"]
        point = [row[k] - base[k] for k in ("accuracy", "brier", "nll")]
        point.append(base["disagreement"] - row["disagreement"])
        for endpoint, estimate, (lo, hi) in zip(ENDPOINTS, point, intervals[method], strict=True):
            bootstrap_rows.append(dict(method=method, metric=endpoint, point=estimate,
                                       ci_low=float(lo), ci_high=float(hi), valid_resamples=n_boot))

    tables = output / "tables"
    figures = output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    write_csv(tables / "main_results.csv", metrics)
    write_csv(tables / "per_prompt_metrics.csv", by_prompt)
    write_csv(tables / "bootstrap_summary.csv", bootstrap_rows)
    write_csv(tables / "cc_thresholds.csv", threshold_rows)
    write_csv(tables / "prior_sensitivity.csv", prior_rows)
    write_json(tables / "supplemental_results.json", supplemental)
    paper_tables(tables, metrics, bootstrap_rows)
    plot_prior(figures, prior_rows)
    plot_log_odds(figures, y, scores, cc_cutoffs)
    print(f"Reproduced {len(np.unique(pairs))} pairs, {len(y)} RTLs, "
          f"{len(np.unique(families))} families, and {n_boot:,} paired bootstrap replicates.")
