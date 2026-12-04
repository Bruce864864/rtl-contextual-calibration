# Extended analyses

The CSV files preserve the original numerical analysis of the complete final test. Levels 1 and 2 recompute the reported values from the stored token log probabilities.

- [Bootstrap](bootstrap) stores the paired family multiplicities, all 10,000 replicate differences, and the pointwise summaries. Family sampling preserves sibling, prompt and method pairing. Batch offsets are refit for M2/M3 per sample. In the balanced common cohort, accuracy equals balanced accuracy.
- [Prompt robustness](prompt_robustness) records pairwise disagreements and the cases that cross each contextual threshold.
- [Prior sensitivity](prior_sensitivity) gives full per-prompt results at assumed prevalences 0.25, 0.40, 0.50, 0.60 and 0.75 on the same balanced cohort.
- [Missing candidates](missing_candidates) links the five final-test anomalies and the all-exact score comparison. Tail truncation yields conditional bounds only when the top-K evidence supports them.
- [Probability reliability](probability_reliability) gives ten-bin empirical and predicted probabilities per method and prompt.
- [Selective prediction](selective_prediction) gives all prefix risk–coverage points, predefined coverage targets and AURC. Ties use the frozen deterministic case-ID hash.
- [Economic decision analysis](economic_decision) gives the complete hypothetical cost grid. Its empirical costs depend on the given penalties and the assumed perfect resolution of referred cases. These analyses are supplementary and outside the five-page report.
