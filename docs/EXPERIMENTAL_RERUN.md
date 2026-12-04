# Optional experimental rerun

The archived score workflows in Levels 1 and 2 are sufficient to reproduce the paper and extended statistics. This page describes a new experiment from pinned inputs. Its outputs are written under .research-local and coexist with the historical record.

## Prepare pinned inputs and replay simulation

The simulator packages below target x86_64 Linux with dpkg-deb available. Install the optional audit requirements. The fetch scripts verify SHA-256 before using any downloaded bytes.

    python -m pip install -r requirements-rerun.txt
    python scripts/fetch_sources.py
    python scripts/fetch_sources.py --verify-only
    python scripts/fetch_rerun_tools.py
    python src/phase1/simulate.py 11
    python src/phase1/simulate.py 12
    python src/phase1/audit.py
    python src/phase1/freeze_plan.py

Run simulations in an isolated environment. The replay uses explicit timeouts, checks upstream inputs for nonportable system tasks, and gives the simulator a minimal environment. It writes raw local logs and numerical summaries under .research-local/phase1. The study's archived P076 targeted check is a separate fixture in the private evidence. The audit applies its documented exclusion even if the public testbench passes that design. The split and prompt builder use seed 211 and the historical audit rules. The archived exact split is the canonical input to reproducing the paper.

Recreate all historical payloads from the four frozen prompt templates, exact source blobs, and request roster. The default compares all request and demonstration-prefix hashes without storing payload content. Add --write-private-plan only to save a local copy of the reconstructed bodies in .research-local.

    python scripts/rebuild_requests.py

Holders of the original Full Research Handoff ZIP can additionally test A/B extraction from every stored provider reply and check the simulator evidence hashes.

    python scripts/verify_private_archive.py /path/to/RTL_CALIBRATION_FULL_RESEARCH_HANDOFF.zip

## Optional paid stages

The historical model identifier is gpt-6.1-terra. Provider access, parameters, output scores, and prices can change. Confirm availability and current worst-case billable rates before opting in. If the historical model or required parameters are unavailable, the historical protocol cannot be replayed unchanged.

The runner is a dry run unless explicitly enabled. For each separately authorized stage it checks the sum of per-request reservations against --max-budget-usd before dispatch. Account for uncached input, any cache writes, output, and token overhead by supplying conservative rates and padding. The estimate enforces a client-side reservation policy. For a billing guarantee, use a provider-side spend control where available. The runner does not retry an attempt and refuses to overwrite a stage directory. An uncertain transport outcome stops the run.

For a dry-run example using the historical estimates, run:

    python scripts/rerun_api.py --stage pilot --max-budget-usd 1 \
      --input-usd-per-million 1.25 --output-usd-per-million 5

To initiate a newly authorized run, supply current verified rates and a USD cap, configure OPENAI_API_KEY through the environment, and add --execute-api. Run and score each stage in order:

1. Execute --stage pilot. Its 12 exact references gate the pilot. Review the scores using python scripts/summarize_rerun.py --stage pilot.
2. Execute --stage supervised_calibration. Run python scripts/summarize_rerun.py --stage supervised_calibration. The scoring step fits and freezes M4/M5 in the ignored workspace from this calibration split only.
3. Execute --stage final_test after the fit is frozen. The runner consumes the reconstructed requests and checks the presence of frozen coefficients. Once all planned slots have settled, run python scripts/summarize_rerun.py --stage final_test to join the fixed labels and score all six methods.

Fresh outputs remain private. The score summarizer leaves absent A/B probabilities missing and applies the same complete-pair filter. The clean-environment audit verified offline reconstruction and the budget preflight. The paid branch has no live execution record in this repository.
