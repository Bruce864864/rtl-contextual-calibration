"""Render and hash the Phase 1 protocol. Intentionally contains no API client."""
from itertools import permutations
import json
from pathlib import Path
from random import Random

import numpy as np
import tiktoken

from audit import SEED
from simulate import RESULTS, digest, dump, manifests

SYSTEM = """You are reviewing a Verilog RTL implementation for functional conformance to the given specification.

Judge only whether the supplied implementation satisfies the specification.

Do not treat coding style preferences or legal Verilog constructs as functional defects unless they violate the specification.

Do not assume that syntactically valid RTL is functionally correct.

A: The implementation is functionally consistent with the specification.

B: The implementation contains a functional defect relative to the specification.

Return exactly one letter: A or B."""

EXAMPLE = "<example>\n<specification>\n{specification}\n</specification>\n<rtl>\n{rtl}\n</rtl>\nAnswer: {label}\n</example>"
QUERY = "<query>\n<specification>\n{specification}\n</specification>\n<rtl>\n{rtl}\n</rtl>\nAnswer:\n</query>"
PARAMS = {
    "model": "gpt-6.1-terra", "reasoning": {"effort": "none"}, "top_p": 1,
    "top_logprobs": 20, "include": ["message.output_text.logprobs"],
    "max_output_tokens": 16, "store": False, "temperature": 0, "service_tier": "default",
}
REFERENCE = (("cf_na", "N/A"), ("cf_empty", ""), ("cf_mask", "[MASK]"))
PUBLIC_RATE = {"uncached_input_per_million": 1., "cache_write_per_million": 1.25,
               "cache_read_per_million": .05, "output_per_million": 5.}
OVERHEAD_ESTIMATE = 64


def canonical_json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def render(block, public, label=None):
    return block.format(specification=public["specification"], rtl=public["candidate_rtl"], label=label)


def payload(prefix, public):
    return {**PARAMS, "instructions": SYSTEM, "input": prefix + "\n\n" + render(QUERY, public)}


def choose_examples(demos, audited):
    examples = {p["pair_id"]: {audited[c]["label"]: audited[c] for c in p["cases"]} for p in demos}
    family = {p["pair_id"]: p["family"] for p in demos}
    all_lengths = [r["rtl_tokens"] + r["spec_tokens"] for pair in examples.values() for r in pair.values()]
    target = float(np.median(all_lengths))
    preferred = None
    for trial in permutations(sorted(examples), 4):
        if len({family[p] for p in trial}) != 4:
            continue
        if sum(examples[p]["A"]["type"] == "sequential" for p in trial) != 2:
            continue
        if len({examples[p]["A"]["source"] for p in trial}) != 2:
            continue
        a,b,c,d = (examples[p] for p in trial)
        used = [a["A"], b["B"], c["A"], d["B"], b["A"], c["B"]]
        lengths = [x["rtl_tokens"] + x["spec_tokens"] for x in used]
        length_swap = abs(lengths[1]-lengths[4]) + abs(lengths[2]-lengths[5])
        rank = (sum(abs(x - target) for x in lengths)+2*length_swap, trial)
        if preferred is None or rank < preferred[0]:
            preferred = rank, [x["id"] for x in used]
    if preferred is None:
        raise ValueError("No independent mixed-source demonstration satisfies the frozen selection rule")
    return preferred[1]


def estimated_cost(rows):
    tokens = sum(row["local_input_tokens"] for row in rows)
    inputs = tokens + OVERHEAD_ESTIMATE*len(rows)
    output = PARAMS["max_output_tokens"]*len(rows)
    return {
        "requests": len(rows), "local_text_input_tokens": tokens,
        "estimated_billable_input_tokens_including_overhead": inputs, "max_output_tokens": output,
        "standard_uncached_estimate_usd": round((inputs+output*PUBLIC_RATE["output_per_million"])/1e6, 6),
        "all_input_at_cache_write_rate_scenario_usd":
            round((inputs*PUBLIC_RATE["cache_write_per_million"]+output*PUBLIC_RATE["output_per_million"])/1e6, 6),
    }


def main():
    by_case = {p["case_id"]: p for p, _ in manifests()}
    audited = {r["id"]: r for r in json.loads((RESULTS / "audited_cases.json").read_text())}
    split = json.loads((RESULTS / "split_manifest.json").read_text())["splits"]
    a1,b2,a3,b4,a2,b3 = choose_examples(split["demonstration"]["pairs"], audited)
    openers = {"P1": [a1,b2,a3,b4], "P2": [b4,a3,b2,a1],
               "P3": [a1,a2,a3,b4], "P4": [a1,b2,b3,b4]}
    prefix = {p: "\n\n".join(render(EXAMPLE, by_case[c], audited[c]["label"]) for c in ids)
              for p, ids in openers.items()}
    encoding = tiktoken.get_encoding("o200k_base")

    def row(prompt, private_id, public):
        request = payload(prefix[prompt], public)
        text_tokens = sum(len(encoding.encode_ordinary(request[k])) for k in ("instructions", "input"))
        return {"prompt": prompt, "private_id": private_id, "local_input_tokens": text_tokens,
                "sha256_canonical_request_json": digest(canonical_json(request))}

    refs = [row(p, name, {"specification": value, "candidate_rtl": value})
            for name, value in REFERENCE for p in openers]

    def rows_for(split_name):
        return [row(p, case_id, by_case[case_id])
                for design in split[split_name]["pairs"] for case_id in design["cases"] for p in openers]

    pilot = rows_for("pilot")
    Random(SEED).shuffle(pilot)
    all_rows = refs + pilot
    for i, request in enumerate(all_rows, 1):
        request["request_number"] = i
        request["stage"] = "content_free" if i <= len(refs) else "pilot"
    dump(RESULTS/"pilot_plan.json", {
        "status": "frozen_offline_pending_independent_review_and_user_approval",
        "seed": SEED, "api_method": "POST /v1/responses", "params": PARAMS,
        "all_inclusive_attempt_cap_after_approval": 140, "retry_limit": 0,
        "request_order": all_rows, "content_free_placeholder_fields": dict(REFERENCE),
        "cost": {
            "assumptions": {"encoding_proxy": "o200k_base", "extra_input_tokens_per_call": OVERHEAD_ESTIMATE,
                            "published_standard_rates_usd": PUBLIC_RATE, "max_output_tokens_each": 16},
            "pilot_including_refs": estimated_cost(all_rows),
            "calibration_future_no_refs": estimated_cost(rows_for("calibration")),
            "final_test_future_no_refs": estimated_cost(rows_for("final_test")),
        },
    })
    dump(RESULTS/"frozen_prompts.json", {
        "instructions": SYSTEM, "example_format": EXAMPLE, "query_format": QUERY, "separator": "\n\n",
        "prompt_order": openers, "prefix_sha256": {p: digest(t) for p, t in prefix.items()},
        "literal_examples": {c: {"specification": by_case[c]["specification"], "rtl": by_case[c]["candidate_rtl"],
                                 "label": audited[c]["label"], "pair_id": audited[c]["pair_id"],
                                 "source": audited[c]["source"]}
                             for c in (a1,b2,a3,b4,a2,b3)},
    })
    assert len(all_rows) == 140 and len({r["sha256_canonical_request_json"] for r in all_rows}) == 140
    print("Frozen demos:", openers)
    print("Prefix o200k_base tokens:", {k: len(encoding.encode_ordinary(v)) for k,v in prefix.items()})
    print("Pilot price:", estimated_cost(all_rows))


if __name__ == "__main__":
    main()
