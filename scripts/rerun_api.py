"""Estimate a stage budget and optionally submit its frozen requests to OpenAI."""
import argparse
import csv
from decimal import Decimal, InvalidOperation
import json
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from rebuild_requests import LOCAL, ROOT, canonical, rebuild

sys.path.insert(0, str(ROOT / "src"))
from calibration import extract_candidates

STAGES = ("pilot", "supervised_calibration", "final_test")
ENDPOINT = "https://api.openai.com/v1/responses"


class RejectRedirects(HTTPRedirectHandler):
    """Keep the credential and request body confined to the configured API endpoint."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def positive_decimal(text):
    try:
        value = Decimal(text)
    except InvalidOperation as error:
        raise argparse.ArgumentTypeError("Expected a positive amount in USD") from error
    if not value.is_finite() or value <= 0:
        raise argparse.ArgumentTypeError("Expected a positive amount in USD")
    return value


def reservation(row, input_rate, output_rate, pad_input, output_cap):
    # Rates are supplied by the operator as upper estimates, including any cache charges.
    input_tokens = int(row["local_input_tokens"]) + pad_input
    return (input_tokens * input_rate + output_cap * output_rate) / Decimal(1_000_000)


def estimate_stage(stage, input_rate, output_rate, pad_input, max_budget):
    settings = json.loads((ROOT / "configs/model_settings.json").read_text())
    with (ROOT / "data/manifests/request_roster.csv").open(newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["stage"] == stage]
    costs = {r["request_id"]: reservation(r, input_rate, output_rate, pad_input,
                                           settings["max_output_tokens"]) for r in rows}
    total = sum(costs.values(), Decimal(0))
    if not costs or total > max_budget:
        raise ValueError(f"{stage}: reserved USD {total} exceeds budget USD {max_budget}")
    return costs, total


def available_earlier_stages(stage, dest):
    if stage != "pilot" and not (dest / "pilot/metrics.json").is_file():
        raise ValueError("Complete the pilot and review its reference outputs before proceeding.")
    if stage == "final_test" and not (dest / "supervised_calibration/frozen_parameters.json").is_file():
        raise ValueError("Freeze coefficients on the supervised calibration split before final testing.")


def execute(stage, costs, total, dest, key, opener, input_padding):
    if dest.is_symlink() or not dest.resolve().is_relative_to(LOCAL.resolve()):
        raise ValueError("Fresh API records must stay inside .research-local")
    available_earlier_stages(stage, dest)
    requests = {r["request_id"]: r for r in rebuild() if r["stage"] == stage}
    if list(requests) != list(costs):
        raise ValueError("Request roster differs from the budget reservation")
    stage_dir = dest / stage
    stage_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    transient = 0
    for req, row in requests.items():
        receipt_path = stage_dir / (req + ".receipt.json")
        receipt = {"request_id": req, "request_sha256": row["request_sha256"],
                   "reserved_usd": str(costs[req]), "status": "reserved"}
        receipt_path.write_text(json.dumps(receipt) + "\n")
        request = Request(ENDPOINT, data=canonical(row["payload"]), method="POST",
                          headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        try:
            with opener.open(request, timeout=60) as response:
                status, blob = response.status, response.read()
        except HTTPError as error:
            status, blob = error.code, error.read()
        except URLError as error:
            raise RuntimeError(f"Uncertain delivery for {req}; stopped without retry.") from error
        (stage_dir / (req + ".json")).write_bytes(blob.replace(key.encode(), b"[REDACTED]"))
        receipt.update(status="answered", http_status=status)
        receipt_path.write_text(json.dumps(receipt) + "\n")
        reference = req.startswith("pilot-") and int(req.split("-")[-1]) <= 12
        if status != 200:
            if reference or not 500 <= status < 600:
                raise RuntimeError(f"Stopped after HTTP {status} for {req}.")
            transient += 1
            if transient >= 2:
                raise RuntimeError(f"Stopped after two consecutive transient failures at {req}.")
            continue
        transient = 0
        reply = json.loads(blob)
        if reference and extract_candidates(reply).status != "ok":
            raise RuntimeError(f"Required exact reference missing at {req}.")
        if reply.get("model") != row["payload"]["model"]:
            raise RuntimeError(f"Unexpected served model for {req}.")
        usage = reply.get("usage")
        if not usage or not all(type(usage.get(k)) is int and usage[k] >= 0 for k in ("input_tokens", "output_tokens")):
            raise RuntimeError(f"Missing billable usage for {req}.")
        # The caller's reservation uses a per-request input-token padding and output cap.
        # Abort remaining requests if observed usage invalidates those assumptions.
        if (usage["input_tokens"] > int(row["local_input_tokens"]) + input_padding
                or usage["output_tokens"] > row["payload"]["max_output_tokens"]):
            raise RuntimeError(f"Observed token usage exceeded the reservation for {req}.")
    (stage_dir / "complete.json").write_text(json.dumps({"attempts": len(requests), "reserved_usd": str(total)}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--max-budget-usd", type=positive_decimal, required=True)
    parser.add_argument("--input-usd-per-million", type=positive_decimal, required=True)
    parser.add_argument("--output-usd-per-million", type=positive_decimal, required=True)
    parser.add_argument("--input-padding-tokens", type=int, default=256)
    parser.add_argument("--execute-api", action="store_true")
    args = parser.parse_args()
    if args.input_padding_tokens < 64:
        parser.error("Input padding must be at least 64 tokens.")
    try:
        costs, total = estimate_stage(args.stage, args.input_usd_per_million, args.output_usd_per_million,
                                       args.input_padding_tokens, args.max_budget_usd)
        print(f"{args.stage}: {len(costs)} reserved requests, estimated upper budget USD {total}.")
        if args.execute_api:
            key = os.environ.get("OPENAI_API_KEY")
            if not key:
                parser.error("Set OPENAI_API_KEY in the environment before explicit execution.")
            execute(args.stage, costs, total, LOCAL / "rerun", key,
                    build_opener(RejectRedirects()), args.input_padding_tokens)
        else:
            print("Dry run. Sent zero requests.")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
