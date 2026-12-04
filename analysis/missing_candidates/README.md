# Missing candidate sensitivity

The primary analysis uses complete sibling pairs under all four prompts. Exact token scores outside that cohort remain available for the all-exact Raw/CC and fixed supervised-method checks.

| Diagnostic | Record |
| --- | --- |
| Final-test anomalies | [One response failure and four missing A scores](../../results/final_test/final_test_missing_candidate_diagnostics.csv) |
| Excluded pairs | [All 32 case–prompt slots in the four removed pairs](../../results/final_test/final_test_excluded_pairs.csv) |
| Coverage and sensitivity | [Common and noncommon denominators and supplemental metrics](../../results/final_test/metrics.json) |
| Pilot and calibration | [Pilot truncation](../../results/pilot/missing_candidate_diagnostics.csv) and [calibration truncation](../../results/supervised_calibration/calibration_missing_candidate_diagnostics.csv) |

Censored bounds document where an omitted label could lie. No bounds are treated as observed probabilities. The one HTTP 500 permits no answer-position estimate.
