# Reproducibility report

## Clean checkout

Verification used a new Git clone with a fresh Python virtual environment on Linux x86-64. Dependencies were installed from requirements.txt. The tested versions were Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, and Matplotlib 3.10.8. The optional audit also used tiktoken 0.14.0 and the hash-verified Icarus Verilog 11.0 and 12.0 Debian packages.

| Command | Result |
| --- | --- |
| python -m pip check | No broken dependency requirements |
| sha256sum -c --quiet SHA256SUMS | All listed release files matched |
| PYTHONPATH=src:scripts python -m unittest discover -s tests -v | 16 tests passed |
| python scripts/reproduce_paper.py | Regenerated paper estimates, three LaTeX tables and prior-sensitivity figure |
| python scripts/reproduce_full_analysis.py | Regenerated and compared full offline outputs, including all 10,000 bootstrap draws, 288 per-prompt cost scenarios, risk–coverage curves, reliability bins, and prior-sensitivity rows |
| python scripts/audit_release.py | Scanned tracked files and Git objects for secrets, private email addresses, local paths, and restricted paths |
| git fsck --full | No object-integrity errors in the clean copy |

The seven exact CC corrections were verified on the 472 common judgments. The 499-score analysis agreed with the larger archived denominator. Absolute tolerance for archive comparisons is 1e-12. The M4/M5 refit on the independent calibration split agrees with the frozen coefficients within normalization and optimization tolerance of 1e-7; the frozen coefficient file is used for final scoring.

| Common final-test result | Raw | Original CC |
| --- | ---: | ---: |
| Correct | 453/472 | 460/472 |
| False rejections | 15 | 8 |
| False acceptances | 4 | 4 |
| Brier | 0.03589026 | 0.02447114 |
| NLL | 0.29847970 | 0.21095290 |
| Mean pairwise disagreement | 2.11864% | 0% |

The unadjusted family-bootstrap intervals for CC vs Raw were +0.27 to +2.94 pp for balanced accuracy, −0.02235 to −0.00208 for Brier, −0.25138 to +0.10741 for NLL, and +0.49 to +4.10 pp for reduced prompt disagreement. All 10,000 draws were valid. Economic costs are hypothetical, and their tables are supplementary.

## Evidence, sources and manuscript

- The two source ZIP manifests, the restored logical manifest, and the 2,233 shared paths were checked against SHA-256. The Full Research Handoff ZIP serves as the canonical private evidence copy.
- The private archive verifier checked every one of 836 raw reply digests, exact literals A and B where available, and missing status. It also checked the indexed original simulator files. A request reconstruction from the pinned upstream source bytes reproduced all 836 canonical payload hashes.
- The source fetcher retrieved and verified 254 pinned upstream files. Both local Icarus replays agreed case by case with the archived outcome, mismatch counts, sample counts, compile and sim exit codes, filenames' oracle hashes, candidate hashes, and port lists for all 228 inputs. The rebuilt split manifest, frozen prompt file, and initial Pilot plan were byte-identical. The P076 targeted fixture is retained in the private evidence.
- The manuscript was separately extracted from the previous final report ZIP and built again with latexmk, pdfTeX and BibTeX. It compiled with five main pages and one reference page. The manuscript is awaiting approval and remains outside the repository. CITATION.cff validated against the 1.2.0 schema.

## Release checks and remaining limits

The local audit covered the tracked snapshot, commit history, and other local Git objects. It looked for common API and GitHub credentials, AWS IDs, credential headers, dot-env files, private emails, and cloud paths. The archived publication copy has no remote and no imported upstream or private Git history. Distributable notices are byte-for-byte copies of their pinned source files. See [third-party notices](THIRD_PARTY_NOTICES.md) for the export boundary and remaining per-item permissions.

GitHub authenticated read access was confirmed. Owner, name, visibility, project-code license, public data scope, and paper inclusion await approval. No repository was created remotely and no tag or push was made. The included workflow was run locally via its commands. GitHub-hosted CI can be checked after a remote exists.

No API calls were made to the model. The optional model runner's default budget preflight was tested locally, including an insufficient-budget failure. Its paid branch was not executed against the provider. Withheld raw model bodies, third-party HDL and specifications, private approvals, full simulator logs, and the paper remain outside the candidate release. Exact reproduction of the study statistics uses the bundled numerical export.
