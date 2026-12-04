# Calibrate Before Review

Evaluating LLM Reliability and Calibration in RTL Bug Detection

**Yuyao Li · University of California, Los Angeles · STATS 211 course research**

This study applies the contextual calibration method of Zhao et al. to functional review of register-transfer level (RTL) designs. A reviewer receives a natural-language specification, one candidate Verilog implementation, and four labeled demonstrations. It returns A for Correct or B for Buggy. The study asks whether calibration improves held-out classification and whether it improves probability scores and prediction agreement across few-shot contexts. [Calibrate Before Use, ICML 2021](https://proceedings.mlr.press/v139/zhao21c.html)

## Dataset and design

The project replayed the testbenches of RTLReviewBench Clean-114 in Icarus Verilog 11.0 and 12.0. Three design pairs were excluded for an interface/specification conflict, a watchdog timeout, and a targeted counterexample to a reference implementation. The remaining 111 pairs span 64 design families. A family-disjoint partition assigns 8 pairs to demonstrations, 16 to a pilot, 24 to supervised calibration, and 63 to final testing. Correct and buggy siblings stay together. The archived model is gpt-6.1-terra. Prompts P1–P4 use label orders ABAB, BABA, AAAB, and ABBB. P2 reverses P1's demonstrations. P3 and P4 change both class composition and exemplar RTL. [RTLReviewBench preprint](https://arxiv.org/abs/2611.21678)

Of 504 final-test attempts, 503 received successful replies and 499 had exact literal A/B log probabilities. The common cohort requires both siblings to have both scores under all four prompts. It contains 59 design pairs, 118 RTL implementations, 28 families and 472 repeated case–prompt judgments. Buggy is the positive class. A false rejection flags correct RTL, and a false acceptance clears buggy RTL.

## Calibration methods

Let d be log P(B) minus log P(A) at the answer token. Every method reports sigmoid of its transformed score and flags Buggy when that score is positive.

| ID | Method | Information used |
| --- | --- | --- |
| M0 | Raw log odds | Candidate scores only |
| M1 | Contextual calibration | Average Buggy probability of N/A, empty, and [MASK] references from the same prompt |
| M2 | Batch calibration, binary ratio implementation | Average raw Buggy probability of an unlabeled target batch |
| M3 | Prior matching | Unlabeled target batch and assumed prevalence, fixed at 0.50 for the main result |
| M4 | Regularized intercept calibration | Independent labeled calibration split |
| M5 | Regularized Platt scaling | Independent labeled calibration split |

M2 and M3 are transductive. M4 and M5 use parameters frozen before final testing. M1 preserves the inverse-reference classification rule of Zhao et al. with the study's ratio-normalized probability readout. [Batch Calibration, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/003e438cf04e3caf0a5c908495e484fe-Abstract-Conference.html)

## Held-out results

| Method | Accuracy | False rejections | False acceptances | Brier | NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw | 95.97% | 15 | 4 | 0.03589 | 0.29848 |
| Contextual | 97.46% | 8 | 4 | 0.02447 | 0.21095 |
| Batch | 95.97% | 15 | 4 | 0.03545 | 0.29572 |
| Prior matching | 97.25% | 7 | 6 | 0.02534 | 0.20031 |
| Intercept | 95.55% | 17 | 4 | 0.03726 | 0.30273 |
| Platt | 95.55% | 17 | 4 | 0.03541 | 0.23481 |

With contextual calibration, accuracy gains 1.48 percentage points and prompt disagreement falls from 2.12% to zero. The 10,000-draw paired family bootstrap uses seed 211. Its pointwise 95% intervals are +0.27 to +2.94 percentage points for balanced accuracy, −0.02235 to −0.00208 for Brier, −0.25138 to +0.10741 for NLL, and +0.49 to +4.10 percentage points for the decrease in disagreement. The intervals are unadjusted for multiplicity. Brier is supplementary under the frozen protocol. On all 499 exact scores, accuracy is 94.79% for Raw and 96.59% for CC. [Final-test tables](results/final_test) · [Bootstrap data](analysis/bootstrap) · [Prompt comparisons](analysis/prompt_robustness)

Prior matching reaches 97.25% accuracy at assumed prevalence 50%. Accuracy drops to 93.22% and 90.68% at assumptions of 40% and 60%. The evaluation cohort stays balanced throughout. This tests misspecification of the calibration prior at fixed data composition. [Prior-sensitivity results](analysis/prior_sensitivity)

## Reproduce from stored data

Install Python 3.12 and run the following from the repository root. Both analysis commands use local data, require no API key, and check their outputs against archived values.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    sha256sum -c --quiet SHA256SUMS

**Level 1** rebuilds the paper statistics, all three LaTeX tables, and the vector prior-sensitivity and raw log-odds figures in build/paper. The log-odds figure marks the four distinct CC cutoffs and the seven Correct judgments whose classifications changed.

    python scripts/reproduce_paper.py

**Level 2** additionally rebuilds the complete statistical analysis, the pilot and supervised-cohort metrics, and all-exact sensitivity checks. It validates all six methods, likelihood and reliability metrics, the 10,000 bootstrap draws, risk–coverage curves, AURC, and the economic cost grids. Outputs go to build/full.

    python scripts/reproduce_full_analysis.py
    PYTHONPATH=src:scripts python -m unittest discover -s tests -v

**Level 3** documents verified upstream retrieval, simulation, family partition and exact prompt reconstruction. An optional model runner defaults to a budget estimate. Execution requires an explicit switch, a declared budget, and credentials. The historical results are reproduced through Levels 1 and 2. [Experimental rerun instructions](docs/EXPERIMENTAL_RERUN.md)

## What's in the repository

| Location | Contents |
| --- | --- |
| [configs/](configs) | Frozen protocol, settings, stopping rules, and fitted parameters |
| [data/](data) | Audited split, prompt templates, 836-slot manifests, and processed token scores |
| [src/](src), [scripts/](scripts), [tests/](tests) | Calibration, analysis, auditing and offline verification code |
| [results/](results) | Original snapshot metrics and case-level results, verified simulator outcomes, and usage estimates |
| [analysis/](analysis) | Inference, robustness, prior, missing-candidate, reliability, selective prediction and cost analysis |
| [paper/](paper) | Reproduced paper tables and prior data, with manuscript release status |
| [docs/](docs) | History, rerun instructions, and release review |

The economic decision experiments are supplementary and outside the five-page manuscript. The cost grid uses hypothetical penalties for false rejections, false acceptances and manual review. The selective prediction analysis preserves coverage and both error types. The research record also includes the pilot interruption, incomplete candidates and the calibration-cohort increase in CC log loss. [Study history](docs/RESEARCH_HISTORY.md) · [Extended analyses](analysis/README.md)

## Data rights and limitations

The package contains extracted numeric log probabilities, labels, outcomes, and evidence digests. Third-party RTL and testbenches, literal request bodies, raw provider responses and private operational records remain in their source locations or the private archive. The frozen commit manifest supports verified retrieval, and holders of the original handoff ZIP can independently verify score extraction against its saved responses. Original project code is MIT-licensed within the author's grant. Third-party materials and study data retain their applicable terms. [License scope](LICENSE_SCOPE.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

The results concern one model and benchmark, four fixed prompts, and 28 observed final-test families. Testbench labels are limited to tested behavior. Public benchmark pretraining exposure remains unknown, and top-K truncation and the complete-pair filter can affect absolute performance. Blank RTL may itself warrant a Buggy label, so content-free references can reflect the removed implementation as well as its context. This analysis measures decision behavior under the benchmark's balanced prevalence.

## Citation

Use the project citation in [CITATION.cff](CITATION.cff). This is a UCLA course research report. [Verification record](REPRODUCIBILITY_REPORT.md)
