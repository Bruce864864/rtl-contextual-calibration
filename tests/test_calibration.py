"""Offline unit and integration tests using small fabricated probability fixtures."""
from copy import deepcopy
from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose
from scipy.special import expit

from calibration import (
    analyze, calibrate, classification_metrics, cluster_bootstrap, cost_sensitive,
    extract_candidates, fit_supervised, log_odds_of_mean, nll, pair_indices,
    prior_shift, prompt_coverage, selective, tie_keys,
)


def reply(token="A", a=-.3, b=-1.7):
    chosen = a if token == "A" else b
    return {"status": "completed", "output": [
        {"type": "reasoning"},
        {"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": token, "logprobs": [
                {"token": token, "logprob": chosen, "bytes": [ord(token)],
                 "top_logprobs": [{"token": "A", "logprob": a, "bytes": [65]},
                                  {"token": "B", "logprob": b, "bytes": [66]}]},
            ]},
        ]},
    ]}


def position(message):
    return message["output"][1]["content"][0]["logprobs"][0]


class CandidateTests(TestCase):
    def test_same_position_and_score(self):
        r = extract_candidates(reply())
        self.assertEqual(r.status, "ok")
        self.assertAlmostEqual(r.score, -1.4)
        self.assertTrue(r.agrees)

    def test_generated_is_observed_candidate(self):
        msg = reply("B")
        position(msg)["top_logprobs"].pop()
        r = extract_candidates(msg)
        self.assertEqual(r.candidate_argmax, "A")
        self.assertFalse(r.agrees)

    def test_no_whitespace_alias_and_no_backfill(self):
        msg = reply()
        position(msg)["top_logprobs"][1] = {"token": " B", "logprob": -.4, "bytes": [32,66]}
        r = extract_candidates(msg)
        self.assertEqual(r.status, "missing_ab_candidate")
        self.assertIsNone(r.score)
        msg["output"][1]["content"][0]["text"] = " A"
        self.assertEqual(extract_candidates(msg).status, "invalid_generated_text")

    def test_nonfinite_invalid_bytes_sentinel_and_misplaced_token(self):
        for prob in (float("nan"), float("-inf"), -9999., .1):
            with self.subTest(logprob=prob):
                self.assertEqual(extract_candidates(reply(b=prob)).status, "invalid_candidate_logprob")
        msg = reply()
        position(msg)["top_logprobs"][1]["bytes"] = [32, 66]
        self.assertEqual(extract_candidates(msg).status, "candidate_bytes_mismatch")
        msg = reply()
        msg["output"][1]["content"][0]["logprobs"].append(deepcopy(position(msg)))
        self.assertEqual(extract_candidates(msg).status, "missing_or_multiple_token_positions")

    def test_failed_incomplete_refusal_and_conflicts(self):
        msg = reply()
        msg["status"] = "incomplete"
        self.assertEqual(extract_candidates(msg).status, "response_not_completed")
        msg = reply()
        msg["output"][1]["content"][0]["type"] = "refusal"
        self.assertEqual(extract_candidates(msg).status, "non_text_or_multiple_content")
        msg = reply()
        position(msg)["top_logprobs"][0]["logprob"] = -.65
        self.assertEqual(extract_candidates(msg).status, "conflicting_candidate_values")


class MethodTests(TestCase):
    def setUp(self):
        self.y = np.array([0, 1, 0, 1, 0, 1])
        self.s = np.array([-1, 3, -.5, 2, -4, -.1])[:, None] + np.array([0, .15, -.4, .2])
        self.refs = np.array([[-1, 1, .5, .4], [0, 1, -.5, .8], [1, 1, .2, .8]])
        self.params = fit_supervised(self.s, self.y)
        self.pairs = np.array(["p1", "p1", "p2", "p2", "p3", "p3"])

    def test_cc_batch_and_prior_are_distinct(self):
        scores = calibrate(self.s, self.refs, self.params)
        for j in range(4):
            q = expit(self.refs[:, j]).mean()
            assert_allclose(scores["M1"][:, j], self.s[:, j] - np.log(q / (1-q)))
            q = expit(self.s[:, j]).mean()
            assert_allclose(scores["M2"][:, j], self.s[:, j] - np.log(q / (1-q)))
            self.assertAlmostEqual(expit(scores["M3"][:, j]).mean(), .5, places=10)
        self.assertFalse(np.allclose(scores["M2"], scores["M3"]))
        self.assertAlmostEqual(expit(self.s[:, 0] - prior_shift(self.s[:, 0], .25)).mean(), .25)
        self.assertEqual(float(log_odds_of_mean([1000., 1000.])), 1000.)

    def test_supervision_and_auroc_monotonicity(self):
        self.assertTrue((self.params["M5"][:, 0] > 0).all())
        self.assertTrue((self.params["M4"][:, 0] == 1).all())
        with self.assertRaises(ValueError):
            fit_supervised(self.s, np.ones(len(self.y)))
        scores = calibrate(self.s, self.refs, self.params)
        slots = pair_indices(self.pairs, self.y)
        all_aucs = [classification_metrics(self.y, s[:, 0], slots)["auroc"] for s in scores.values()]
        assert_allclose(all_aucs, all_aucs[0])
        self.assertAlmostEqual(nll(np.array([0, 1]), np.array([1000., -1000.])), 1000.)

    def test_pair_complete_coverage(self):
        scores = self.s.copy()
        scores[1, 0] = np.nan
        keep, report = prompt_coverage(scores, self.y, self.pairs)
        self.assertEqual(keep.tolist(), [False, False, True, True, True, True])
        self.assertEqual(report["common_pairs"], 2)
        self.assertAlmostEqual(report["overall"], 23/24)

    def test_classification_metrics_and_costs(self):
        expected = classification_metrics(self.y, self.s[:, 0], pair_indices(self.pairs, self.y))
        self.assertAlmostEqual(expected["far"], 1/3)
        self.assertEqual(expected["frr"], 0.)
        self.assertAlmostEqual(expected["pair_accuracy"], 2/3)
        losses = cost_sensitive(np.array([0, 1, 1, 0]), np.array([-10., -10., 10., 0.]), 5, .25)
        self.assertEqual((losses["accept"], losses["flag"], losses["refer"]), (2, 1, 1))
        self.assertEqual(losses["false_accept"], 1)
        self.assertAlmostEqual(losses["mean_cost"], 5.25/4)

    def test_equal_coverage_and_label_independent_ties(self):
        scores = np.array([1., 1., -1., -1., -1., 1.])
        keys = tie_keys(["1", "2", "3", "4", "5", "6"])
        a = selective(self.y, scores, keys)
        perm = [5,2,0,1,4,3]
        b = selective(self.y[perm], scores[perm], keys[perm])
        assert_allclose(a["risk_curve"], b["risk_curve"])
        self.assertEqual(a["coverage_grid"][.5]["retained"], 3)

    def test_design_family_bootstrap_and_refit_methods(self):
        fam = np.array(["familyA"]*4 + ["familyB"]*2)
        checks = []

        def check(i):
            for pair in np.unique(self.pairs):
                self.assertEqual(int(((self.pairs[i] == pair) & (self.y[i] == 0)).sum()),
                                 int(((self.pairs[i] == pair) & (self.y[i] == 1)).sum()))
            self.assertEqual((self.pairs[i] == "p1").sum(), (self.pairs[i] == "p2").sum())
            adjusted = calibrate(self.s[i], self.refs, self.params)
            checks.append(float((adjusted["M0"] - adjusted["M2"])[0, 0]))
            return {"accuracy_like": float((adjusted["M3"][:, 0] > 0).mean())}

        result = cluster_bootstrap(fam, check, n_resamples=60)
        self.assertEqual(result["accuracy_like"]["valid_resamples"], 60)
        self.assertGreater(len(set(checks)), 1)
        test = analyze(self.y, np.arange(len(self.y)), self.pairs, self.s, self.refs, self.params, secondary=True)
        self.assertIn("M5.P4.cost.10.0.75.mean_cost", test)
        self.assertIn("primary.disagreement_reduction", test)
