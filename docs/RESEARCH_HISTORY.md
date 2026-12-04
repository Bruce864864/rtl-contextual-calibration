# Research record

All four experimental stages preceded the manuscript. This archive retains useful negative and uncertain results and the frozen counts and decisions.

| Stage | Experiment | Archived outcomes |
| --- | --- | --- |
| 1 | Simulation audit and family-disjoint partition | 114 pairs replayed in Icarus 11.0/12.0, with identical 113 pass, 113 functional fail, and 2 watchdog outcomes. P032, P068 and P076 were excluded. |
| 2 | Pilot, four contexts | 12 valid content-free references and 127 of 128 RTL scores were exact. Three pilot score transformations and Raw were compared across 15 common pairs. |
| 3 | Supervised calibration | 192 attempted and 191 exact. The unchanged four-prompt complete-pair rule yielded 23 pairs for independent fitting of M4/M5. |
| 4 | Frozen final test | 504 attempted, 503 HTTP 200, 499 exact, and 59 complete pairs. The only HTTP 500 reported no usage. |

The initial pilot stopped at pilot-056 under the first stop policy because literal A was truncated in a completed response selecting B. The 12 content-free references had already passed. The revised policy continued only with slots 057–140 and tolerated isolated candidate omissions without imputing log odds or retrying. Authentication, model or parameter mismatch, systemic failure, integrity errors and the local budget gate remained stops. There were 56 original attempts and 84 continuation attempts. [Pilot checkpoints](../results/pilot) · [Revision record](../configs/pilot_stop_policy.json)

The final-test cohort excluded four pairs because one query failed and four successful queries lacked literal A. Each removed pair leaves all eight case–prompt slots outside the common cohort. Complementary exact scores are retained separately. CC increased negative log likelihood in the supervised-calibration cohort (0.03751 to 0.07752); this diagnostic was measured on the same cohort used to fit supervised methods. On final testing, CC lowered Brier, and the uncertainty interval for NLL included zero. [Missing-candidate data](../analysis/missing_candidates) · [Supervised metrics](../results/supervised_calibration/metrics.json)

The historical normalized ledger has 836 attempts: 140 pilot, 192 calibration, and 504 final test. The sum of the measured local cost estimates is US$2.22697000. Usage for the single HTTP 500 was unavailable, so its actual cost is unknown. Retry count was zero. [Usage ledger](../results/accounting/api_requests.csv) · [Cumulative budget](../results/accounting/cumulative_budget.json)

The private original ZIPs and the historical phase handoffs are recorded by name and digest. They include approvals and private operational details. The candidate release exports their research-facing timeline and decision rules and does not duplicate those documents or embed historical ZIPs. [Input archive fingerprints](../data/manifests/archive_provenance.json) · [Historical artifact provenance](../data/manifests/historical_artifact_provenance.json)
