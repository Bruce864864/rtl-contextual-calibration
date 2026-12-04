# Third-party notices and data provenance

This review applies to the author-approved numeric release. The MIT grant covers only original project code that the author can license. Upstream terms apply to third-party material. Research data and the manuscript remain outside the code license. [License scope](LICENSE_SCOPE.md)

## Upstream pins

| Source | Immutable revision | Terms at that revision | Role in the study |
| --- | --- | --- | --- |
| [RTLReviewBench](https://github.com/yasirmahmud/RTLReviewBench/tree/981829ed46061adc2a2591f86f5eae5227518cbe) | 981829ed46061adc2a2591f86f5eae5227518cbe | [MIT license](docs/licenses/RTLReviewBench-LICENSE) | Clean-114 specifications, candidates, labels, and upstream source mapping |
| [RTLRepairBench](https://github.com/Evaaaz/RTLRepairBench/tree/17709198a89344c25e8ac78f119a9d29b06d29e9) | 17709198a89344c25e8ac78f119a9d29b06d29e9 | [Apache-2.0 license](docs/licenses/RTLRepairBench-LICENSE), [NOTICE](docs/licenses/RTLRepairBench-NOTICE), [scope of upstream rights](docs/licenses/RTLRepairBench-THIRD_PARTY_NOTICES.md) | RealBug lineage, evaluator testbenches and divergence records |
| [ChipBench](https://github.com/zhongkaiyu/ChipBench/tree/b4ba3a06759804ec88c26c3cf15b28b9a90b3443) | b4ba3a06759804ec88c26c3cf15b28b9a90b3443 | [MIT license and inherited notices](docs/licenses/ChipBench-LICENSE) | Reference RTL and testbench pairs |
| [VerilogEval](https://github.com/NVlabs/verilog-eval/tree/c498220d0a52248f8e3fdffe279075215bde2da6) | c498220d0a52248f8e3fdffe279075215bde2da6 | [MIT license and inherited notices](docs/licenses/VerilogEval-LICENSE) | Original testbenches and references for cross-checking embedded oracles |

The repository-level MIT and Apache-2.0 grants apply within each upstream grant's scope and require preserving notices when redistributing covered material. The RTLRepairBench notice explicitly separates repository authors' work from inherited data and hosted model artifacts. Its MG-Verilog and RTLLM historical references do not extend a blanket grant to per-item source material. The upstream package-level terms and source paths were checked against the pinned commits. A per-design redistribution review for inherited specifications, RTL, and testbenches remains open.

The numeric release bundles numerical summaries, archived log probabilities, benchmark IDs and labels, derived audit classifications, code, and the exact upstream attribution files. It provides a source manifest with path and SHA-256 per blob, and case-level records with source, task, label, and oracle file digests. The optional fetcher writes third-party files to an ignored local directory. [Immutable input manifest](data/manifests/upstream_sources.json) · [Audited case provenance](results/audit/audited_cases.json)

## Model requests, responses and logs

The request bodies embed the upstream specifications, demonstrations and RTL. Their roster, fixed settings, payload digests and original reply digests are included. The bodies are reconstructed from verified upstream bytes into a local ignored directory. Raw API responses, including provider IDs, response text beyond numeric extraction, and operational metadata remain in the private evidence. Historical account-specific API permissions and authorization text are absent from the candidate release. The numeric export stores exact A/B scores, failure status and censor diagnostics. It preserves no candidate inference trace or other provider text.

The OpenAI Services Agreement addresses ownership of inputs and assignment of OpenAI's interest in outputs, subject to the applicable agreement and law. That provision does not grant rights in embedded third-party materials. The service agreement and sharing policy were reviewed as published. Any broader release of raw responses requires a separate rights and privacy review and the author's approval. The numeric analysis remains attributable to outputs from the OpenAI model identified in the experiment records. [OpenAI Services Agreement](https://openai.com/policies/business-terms/) · [Sharing and publication policy](https://openai.com/policies/sharing-publication-policy/)

Raw simulator logs and the upstream-dependent targeted fixture stay with the private archive. Simulator summaries retain outcomes, mismatch and sample counts, oracle source references and hashes. The log index preserves all available original file hashes without copying simulator paths or source text. [Simulation evidence index](data/manifests/simulation_evidence.csv)

## Tool dependencies

The optional rerun procedure obtains Icarus Verilog upstream packages via Debian and the o200k_base merge table via the pinned tiktoken npm package. Icarus is distributed under GPL terms with component notices. tiktoken is MIT-licensed. Both are obtained separately, and their package or encoding digests are verified. Python requirements install the numerical analysis packages from their publishers. [Icarus Verilog package](https://packages.debian.org/trixie/iverilog) · [tiktoken source and license](https://github.com/openai/tiktoken) · [Tool pin manifest](configs/rerun_tools.json)
