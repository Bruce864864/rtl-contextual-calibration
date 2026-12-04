"""Replay the published Clean-114 sources with the pinned upstream oracles."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

PHASE = Path(__file__).resolve().parent
PROJECT = PHASE.parents[1]
LOCAL = PROJECT / ".research-local"
SOURCES = LOCAL / "upstream"
MANIFESTS = SOURCES / "RTLReviewBench/manifests"
RESULTS = LOCAL / "phase1"
FLAGS = ["-Wall", "-Winfloop", "-Wno-timescale", "-g2012", "-s", "tb"]
MISMATCH = re.compile(r"(?m)^\s*Mismatches:\s*(\d+)\s+in\s+(\d+)\s+samples\s*$")
UNSAFE = re.compile(r"(?i)`\s*(?:include|pragma)\b|\$(?:system|shell|fopen|readmem[bh]|writemem[bh]|fread|fwrite|loadvpi)\b")
PORT = re.compile(r'(?m)^\s*\.port_info\s+(\d+)\s+/(INPUT|OUTPUT|INOUT)\s+(\d+)\s+"([^"]+)";')


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def manifests():
    public = jsonl(MANIFESTS / "v2_clean114_public.jsonl")
    gold = json.loads((MANIFESTS / "v2_clean114_gold.json").read_text())
    assert len({x["case_id"] for x in public}) == len(public)
    labels = {x["case_id"]: x for x in gold}
    assert len(labels) == len(gold) == len(public) and labels.keys() == {x["case_id"] for x in public}
    for row in public:
        label = labels[row["case_id"]]
        assert all(row[key] == label[key] for key in ("case_id", "pair_id", "dataset_source"))
        yield row, label


def normalize_testbench(text):
    text = re.sub(r"(?m)^\s*\$dump(?:file|vars)\s*\([^\n]*?\)\s*;\s*$", "", text)
    return re.sub(r"\s+", "", text)


def oracles():
    vendors = SOURCES / "RTLRepairBench"
    by_task = {x["id"].split(":", 1)[1]: x["meta"] for x in jsonl(vendors / "data/eval_tasks.jsonl")}
    realbugs = {x["id"]: x for x in jsonl(vendors / "data/repairbench_realbugs.jsonl")}
    for row, label in manifests():
        task = label["upstream_task_id"]
        category = label["category"]
        if row["dataset_source"] == "ChipBench":
            folder = f"ChipBench/Verilog Debugging/dataset_debug_zero_shot_{category}"
            locations = [f"{folder}/{task}_{suffix}.sv" for suffix in ("test", "ref")]
            files = {name: (SOURCES / loc).read_text() for name, loc in zip(("tb.sv", "ref.sv"), locations)}
            vendor_trace = None
            secondary_hashes = None
        else:
            location = f"RTLRepairBench/data/eval_tasks.jsonl#verilogeval:{task}:meta.testbench"
            locations = [location]
            files = {"tb.sv": by_task[task]["testbench"]}
            match = re.search(r"_(base|tuned)_(\d+)_buggy\.log$", label["verification"]["log_paths"][0])
            if not match or match[1] != category.removeprefix("realbug_"):
                raise ValueError(f"Unrecognized source reference: {row['case_id']}")
            vendor_id = f"realbug:{task}:{match[1]}:{match[2]}"
            vendor_trace = {"id": vendor_id, **realbugs[vendor_id]["divergence_trace"]}
            direct = SOURCES / "VerilogEval/dataset_spec-to-rtl"
            tb_path = direct / f"{task}_test.sv"
            ref_path = direct / f"{task}_ref.sv"
            reference = ref_path.read_text()
            renamed = re.sub(r"(?m)^(\s*module\s+)\w+", r"\g<1>RefModule", reference, count=1)
            secondary_hashes = {
                "test_sha256": digest(tb_path.read_text()),
                "ref_sha256": digest(reference),
                "embedded_equals_test_plus_renamed_ref_ignoring_whitespace_and_wave_dumps":
                    normalize_testbench(files["tb.sv"]) == normalize_testbench(tb_path.read_text() + renamed),
            }
        yield row, label, files, locations, vendor_trace, secondary_hashes


def execute(command, cwd, timeout):
    # Explicit minimal environment keeps simulator processes independent of API credentials.
    env = {"PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C", "TMPDIR": str(cwd)}
    try:
        result = subprocess.run(command, cwd=cwd, env=env, timeout=timeout, capture_output=True, check=False)
        return result.returncode, result.stdout, result.stderr, False
    except subprocess.TimeoutExpired as error:
        return None, error.stdout or b"", error.stderr or b"", True


def replay(item, version):
    row, label, files, locations, vendor_trace, secondary_hashes = item
    candidate = row["candidate_rtl"]
    case_id = row["case_id"]
    base = LOCAL / "tools" / f"icarus{version}" / "usr"
    target = base / "lib/x86_64-linux-gnu/ivl"
    compile_cmd = [str(base / "bin/iverilog"), "-B", str(target), *FLAGS, "-o", "sim.vvp", *files, "design.sv"]
    sim_cmd = [str(base / "bin/vvp"), "-M", str(target), "sim.vvp"]
    expected = "pass" if label["candidate_role"] == "correct" else "functional_fail"
    logs = RESULTS / "logs" / f"icarus{version}" / case_id
    logs.mkdir(parents=True, exist_ok=True)
    record = {
        "case_id": case_id, "pair_id": row["pair_id"], "source": row["dataset_source"],
        "is_sequential": label["is_sequential"], "role": label["candidate_role"],
        "expected": expected, "candidate_sha256": digest(candidate),
        "oracle_locations": locations, "oracle_sha256": {name: digest(text) for name, text in files.items()},
        "upstream_divergence_trace": vendor_trace, "verilogeval_crosscheck": secondary_hashes,
        "official_verification": label["verification"], "compiler": f"Icarus Verilog {version}.0",
        "compile_cmd": compile_cmd, "sim_cmd": sim_cmd, "compile_timeout_s": 15, "sim_timeout_s": 10,
        "compile_exit": None, "sim_exit": None, "log_dir": str(logs.relative_to(PROJECT)),
        "mismatches": None, "samples": None, "dut_ports": None,
    }
    for name, text in {"design.sv": candidate, **files}.items():
        hits = sorted(set(UNSAFE.findall(text)))
        if hits:
            record.update(outcome="source_requires_review", flagged_tasks=hits, flagged_file=name)
            return record
    with TemporaryDirectory(prefix="rtl-sim-") as tmp:
        cwd = Path(tmp)
        for name, text in {"design.sv": candidate, **files}.items():
            (cwd / name).write_text(text, encoding="utf-8")
        for step, command, timeout in (("compile", compile_cmd, 15), ("sim", sim_cmd, 10)):
            status, stdout, stderr, timed_out = execute(command, cwd, timeout)
            record[f"{step}_exit"] = status
            (logs / f"{step}.stdout").write_bytes(stdout)
            (logs / f"{step}.stderr").write_bytes(stderr)
            if timed_out or status != 0:
                record["outcome"] = f"{step}_{'timeout' if timed_out else 'error'}"
                return record
            if step == "compile":
                script = (cwd / "sim.vvp").read_text(errors="replace")
                scope = next((line for line in script.split("\n") if '.scope module,' in line and '"TopModule"' in line), "")
                if scope:
                    prefix = script.split(scope, 1)[1].split(".scope ", 1)[0]
                    record["dut_ports"] = [list(p) for p in PORT.findall(prefix)]
        combined = stdout.decode("utf-8", errors="replace")
        totals = MISMATCH.findall(combined)
        if len(totals) == 1:
            record["mismatches"], record["samples"] = map(int, totals[0])
        if re.search(r"(?m)^\s*TIMEOUT\s*$", combined):
            record["outcome"] = "testbench_timeout"
        elif len(totals) != 1:
            record["outcome"] = "ambiguous_testbench_summary"
        else:
            mismatches, samples = record["mismatches"], record["samples"]
            record["outcome"] = (
                "invalid_sample_count" if not 0 <= mismatches <= samples or samples == 0
                else "functional_fail" if mismatches else "pass"
            )
        return record


def main():
    version = sys.argv[1] if len(sys.argv) > 1 else "11"
    if version not in {"11", "12"}:
        raise SystemExit("Use Icarus Verilog major version 11 or 12.")
    if not (LOCAL / "tools" / f"icarus{version}" / "usr" / "bin" / "iverilog").is_file():
        raise SystemExit(f"Install Icarus Verilog {version}.0 in .research-local/tools/icarus{version}.")
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda item: replay(item, version), oracles()))
    dump(RESULTS / f"simulation_icarus{version}.json", rows)
    print("Overall", Counter(row["outcome"] for row in rows))
    problems = [row for row in rows if row["outcome"] != row["expected"]]
    print("Exceptions", [(r["case_id"], r["role"], r["outcome"], r.get("flagged_tasks")) for r in problems])
    print("DUT port lists missing:", [r["case_id"] for r in rows if not r["dut_ports"]])


if __name__ == "__main__":
    main()
