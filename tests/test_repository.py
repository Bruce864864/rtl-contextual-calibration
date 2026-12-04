from collections import Counter
from decimal import Decimal
import csv
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from calibration import log_odds_of_mean
from report_analysis import complete_case_matrix, load_inputs, read_csv
from rerun_api import estimate_stage
from verification import read_json

ROOT = Path(__file__).resolve().parents[1]


class RepositoryTests(unittest.TestCase):
    def test_split_families_and_siblings_are_disjoint(self):
        manifest = read_json(ROOT / "data/splits/split_manifest.json")
        family_owner, pair_owner, cases = {}, {}, set()
        for stage, split in manifest["splits"].items():
            self.assertEqual(split["pair_count"], len(split["pairs"]))
            self.assertEqual(split["family_count"], len({p["family"] for p in split["pairs"]}))
            for pair in split["pairs"]:
                self.assertNotIn(pair["pair_id"], pair_owner)
                pair_owner[pair["pair_id"]] = stage
                self.assertEqual(family_owner.setdefault(pair["family"], stage), stage)
                self.assertEqual(len(set(pair["cases"])), 2)
                for case in pair["cases"]:
                    self.assertNotIn(case, cases)
                    cases.add(case)
        self.assertEqual((len(pair_owner), len(family_owner), len(cases)), (111, 64, 222))
        self.assertTrue(set(manifest["exclusions"]).isdisjoint(pair_owner))

    def test_historical_roster_and_censored_scores(self):
        with (ROOT / "data/manifests/request_roster.csv").open(newline="") as file:
            roster = list(csv.DictReader(file))
        self.assertEqual(len({r["request_id"] for r in roster}), 836)
        self.assertEqual(Counter(r["stage"] for r in roster), {
            "pilot": 140, "supervised_calibration": 192, "final_test": 504,
        })
        final = read_csv("final_test_scores.csv")
        exact = [r for r in final if r["candidate_extraction_status"] == "ok"]
        missing = [r for r in final if r["candidate_extraction_status"] != "ok"]
        self.assertEqual(len(exact), 499)
        self.assertEqual(sum(row["http_status"] == "500" for row in missing), 1)
        self.assertEqual(sum(row["missing_candidate"] == "A" for row in missing), 4)
        self.assertTrue(all(not row["raw_log_odds"] for row in missing))
        y, pairs, families, scores = complete_case_matrix(final)
        self.assertEqual((scores.shape, len(set(pairs)), len(set(families))), ((118, 4), 59, 28))
        self.assertEqual(Counter(y), {False: 59, True: 59})

    def test_log_odds_figure_uses_four_frozen_thresholds(self):
        _, _, references, _, truth, _, _, scores, *_ = load_inputs()
        cutoffs = log_odds_of_mean(references, axis=0)
        self.assertTrue(np.all(np.diff(np.sort(cutoffs)) > 0))
        changed = (scores > 0) & (scores <= cutoffs)
        self.assertEqual(changed[~truth].sum(axis=0).tolist(), [2, 1, 2, 2])
        self.assertEqual(changed[truth].sum(axis=0).tolist(), [0, 0, 0, 0])

    def test_frozen_supervised_and_implementation_digests(self):
        protocol = read_json(ROOT / "configs/frozen_analysis_protocol.json")
        for path, key in [
            ("configs/frozen_supervised_calibration_parameters.json", "supervised_parameters_sha256"),
            ("src/calibration.py", "analysis_code_sha256"),
        ]:
            self.assertEqual(sha256((ROOT / path).read_bytes()).hexdigest(), protocol[key])

    def test_budget_rejects_stage_before_any_paid_request(self):
        with patch("rerun_api.build_opener", side_effect=AssertionError("Network called during estimate")):
            with self.assertRaisesRegex(ValueError, "exceeds budget"):
                estimate_stage("pilot", Decimal("1.25"), Decimal("5"), 256, Decimal("0.001"))
            costs, total = estimate_stage("pilot", Decimal("1.25"), Decimal("5"), 256, Decimal("1"))
        self.assertEqual(len(costs), 140)
        self.assertEqual(total, Decimal("0.4145925"))

    def test_extraction_demo_order(self):
        plan = json.loads((ROOT / "data/prompts/frozen_templates.json").read_text())
        order = plan["prompt_order"]
        self.assertEqual(order["P1"], list(reversed(order["P2"])))
        labels = plan["demonstration_labels"]
        self.assertEqual(["".join(labels[c] for c in order[p]) for p in order], ["ABAB", "BABA", "AAAB", "ABBB"])


if __name__ == "__main__":
    unittest.main()
