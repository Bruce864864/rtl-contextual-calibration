"""Reconstruct and hash all historical request payloads without calling a model."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".research-local"
REFERENCES = {"cf_na": "N/A", "cf_empty": "", "cf_mask": "[MASK]"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def verify_bytes(blob, expected, label):
    if sha256(blob).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {label}")


def rebuild():
    metadata = json.loads((ROOT / "data/prompts/frozen_templates.json").read_text())
    settings = json.loads((ROOT / "configs/model_settings.json").read_text())
    upstream = json.loads((ROOT / "data/manifests/upstream_sources.json").read_text())
    source = "manifests/v2_clean114_public.jsonl"
    blob = (LOCAL / "upstream/RTLReviewBench" / source).read_bytes()
    verify_bytes(blob, upstream["repositories"]["RTLReviewBench"]["file_sha256"][source], source)
    designs = {r["case_id"]: r for r in map(json.loads, blob.splitlines())}

    def body(row):
        return {"specification": row["specification"], "rtl": row["candidate_rtl"]}

    separator = metadata["separator"]
    prefixes = {}
    for prompt, case_ids in metadata["prompt_order"].items():
        examples = [metadata["example_format"].format(
            **body(designs[case]), label=metadata["demonstration_labels"][case],
        ) for case in case_ids]
        prefixes[prompt] = separator.join(examples)
        verify_bytes(prefixes[prompt].encode(), metadata["prefix_sha256"][prompt], prompt)
    with (ROOT / "data/manifests/request_roster.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if row["case_id"]:
                query = body(designs[row["case_id"]])
            else:
                text = REFERENCES[row["content_free_type"]]
                query = {"specification": text, "rtl": text}
            payload = {
                **settings, "instructions": metadata["instructions"],
                "input": prefixes[row["prompt_id"]] + separator + metadata["query_format"].format(**query),
            }
            verify_bytes(canonical(payload), row["request_sha256"], row["request_id"])
            yield {k: row[k] for k in ("request_id", "stage", "request_sha256", "local_input_tokens")} | {"payload": payload}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-private-plan", action="store_true",
                        help="Write reconstructed request bodies under the ignored .research-local directory")
    args = parser.parse_args()
    rows = list(rebuild())
    if args.write_private_plan:
        path = LOCAL / "rebuilt_requests.jsonl"
        with path.open("x", encoding="utf-8") as file:
            for row in rows:
                file.write(canonical(row).decode() + "\n")
        print(f"Private plan written to {path.relative_to(ROOT)}.")
    print(f"Verified {len(rows)} historical request payloads without sending any of them.")


if __name__ == "__main__":
    main()
