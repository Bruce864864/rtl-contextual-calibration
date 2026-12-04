"""Verify exported scores against the original private handoff ZIP without extracting it."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calibration import extract_candidates

SCORE_TABLES = {
    "pilot": ("pilot_complete", ("pilot_scores", "content_free_scores")),
    "supervised_calibration": ("supervised", ("supervised_calibration_scores",)),
    "final_test": ("final_test", ("final_test_scores",)),
}


def records(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def equal_digest(blob, digest, name):
    if sha256(blob).hexdigest() != digest:
        raise ValueError(f"Archive evidence differs for {name}")


def verify(archive_path):
    provenance = json.loads((ROOT / "data/manifests/archive_provenance.json").read_text())
    handoff = next(x for x in provenance if x["name"] == "RTL_CALIBRATION_FULL_RESEARCH_HANDOFF.zip")
    equal_digest(archive_path.read_bytes(), handoff["sha256"], handoff["name"])
    roster = {r["request_id"]: r for r in records(ROOT / "data/manifests/request_roster.csv")}
    inspected = set()
    with ZipFile(archive_path) as archive:
        for stage, (folder, tables) in SCORE_TABLES.items():
            for name in tables:
                for row in records(ROOT / "data/processed" / (name + ".csv")):
                    req = row["request_id"]
                    identity = roster[req]
                    if req in inspected or identity["stage"] != stage:
                        raise ValueError(f"Duplicate or mismatched planned slot: {req}")
                    inspected.add(req)
                    base = f"results/{folder}"
                    receipt = json.loads(archive.read(f"{base}/attempts/{req}.json"))
                    blob = archive.read(f"{base}/{receipt['response_path']}")
                    equal_digest(blob, identity["response_sha256"], req)
                    if receipt["request_sha256"] != identity["request_sha256"]:
                        raise ValueError(f"Request digest differs: {req}")
                    if str(receipt["http_status"]) != row["http_status"]:
                        raise ValueError(f"HTTP status differs: {req}")
                    if receipt["http_status"] != 200:
                        if row["logprob_A"] or row["logprob_B"]:
                            raise ValueError(f"Unexpected score on failed slot: {req}")
                        continue
                    parsed = extract_candidates(json.loads(blob))
                    if parsed.status != row["candidate_extraction_status"]:
                        raise ValueError(f"Candidate status differs: {req}")
                    if parsed.status == "ok" and (parsed.logprob_a, parsed.logprob_b) != (
                        float(row["logprob_A"]), float(row["logprob_B"]),
                    ):
                        raise ValueError(f"Token log probabilities differ: {req}")
        for row in records(ROOT / "data/manifests/simulation_evidence.csv"):
            name = row["archive_path"]
            equal_digest(archive.read(name), row["sha256"], name)
    if inspected != set(roster):
        raise ValueError("Archive roster was not completely inspected")
    print(f"Verified {len(inspected)} response digests and their exact A/B scores or missing status.")
    print("Verified the indexed simulator evidence digests and the handoff ZIP digest.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("handoff_zip", type=Path)
    args = parser.parse_args()
    verify(args.handoff_zip)


if __name__ == "__main__":
    main()
