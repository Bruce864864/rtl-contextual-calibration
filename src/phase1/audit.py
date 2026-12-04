"""Audit official data and freeze the eligible design-family partition."""
from collections import Counter, defaultdict
from itertools import combinations, permutations
import json
import re

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
import tiktoken

from simulate import LOCAL, MANIFESTS, RESULTS, digest, dump, jsonl, manifests

os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(LOCAL / "tokenizer"))

SEED = 211
SPLITS = {"demonstration": 8, "pilot": 16, "calibration": 24, "final_test": 63}
EXCLUSIONS = {
    "P032": "The siblings have different named interfaces. The spec lists q as input; the testbench wires q as output and never connects the buggy dout.",
    "P068": "Both siblings reach the upstream testbench watchdog despite interpretable mismatch counts.",
    "P076": "C151 passes the upstream testbench but contradicts the published K-map at ab=10, cd=11 (required 1, actual mux_in[2]=~d=0). See paper Appendix D.",
}
COMMENT = re.compile(r'"(?:\\.|[^"\\])*"|/\*.*?\*/|//[^\n]*', re.S)
HINT = re.compile(r"(?i)\b(bugg?y|defect|fix(?:ed)?|golden|wrong|incorrect|error|mismatch|repair|hint|should be|correct\.sv|RefModule|testbench|TODO)\b")
FORBIDDEN = re.compile(r"(?i)\b(?:[CP]\d{3}|Prob\d{3}(?:_[\w-]+)?|RefModule|(?:buggy|correct|golden|design|testbench)\.sv|RTLReviewBench|RTLRepairBench|VerilogEval|ChipBench)\b")
MANUAL_FAMILIES = [
    (("P001", "P002", "P012", "P013", "P014"), "ChipBench overlapping/non-overlapping sequence detectors"),
    (("P003", "P004", "P005"), "ChipBench width converters with related data packing"),
    (("P007", "P017"), "ChipBench counter variants"),
    (("P019", "P029"), "vector bit reversal at different widths"),
    (("P034", "P036", "P037", "P038", "P057", "P058"), "related VerilogEval counter variants"),
    (("P093", "P094"), "related truth-table / Boolean minimization exercises"),
    (("P069", "P074", "P079", "P081", "P082", "P083", "P095", "P112", "P114"), "VerilogEval circuit schematic/diagram series"),
    (("P039", "P042", "P043", "P062"), "clock/reset/enable DFF variants"),
    (("P041", "P048", "P056", "P065"), "edge detection/capture and dual-edge variants"),
    (("P087", "P089", "P090", "P091", "P096", "P097"), "related VerilogEval FSM implementation variants"),
    (("P066", "P080", "P111", "P116"), "related FSM combinational or one-hot exercises"),
    (("P102", "P110", "P117", "P120"), "VerilogEval Lemmings progression"),
    (("P106", "P113", "P119"), "serial receiver / data assembly variants"),
]


def no_comments(text):
    return COMMENT.sub(lambda m: m[0] if m[0].startswith('"') else " ", text)


def specification_body(text):
    text = re.sub(r"(?m)^\s*[-*]\s*(?:input|output|inout).*\n?", " ", text)
    text = re.sub(r"I would like you to implement.*?specified\.", " ", text, flags=re.I | re.S)
    return " ".join(text.lower().split())


def rtl_normal(text):
    return re.sub(r"\s+", "", no_comments(text))


def describe(values):
    a = np.asarray(values)
    return {
        "n": len(a), "min": int(a.min()), "p25": float(np.quantile(a, .25)), "median": float(np.median(a)),
        "mean": round(float(a.mean()), 3), "p75": float(np.quantile(a, .75)), "p90": float(np.quantile(a, .9)),
        "max": int(a.max()),
    }


def duplicate_groups(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row["id"])
    return [ids for ids in groups.values() if len(ids) > 1]


def track_relationships():
    def read(name):
        gold = json.loads((MANIFESTS / f"{name}_gold.json").read_text())
        public = jsonl(MANIFESTS / f"{name}_public.jsonl")
        assert {r["case_id"] for r in public} == {r["case_id"] for r in gold}
        return {r["case_id"]: r for r in gold}, {r["case_id"]: r for r in public}
    clean, clean_txt = read("v2_clean114")
    full, full_txt = read("v2")
    hard, hard_txt = read("hard")
    syn, _ = read("syn")
    assert all(full[k] == row and full_txt[k] == clean_txt[k] for k, row in clean.items())
    assert all(clean[k] == row and clean_txt[k] == hard_txt[k] for k, row in hard.items())
    artifact_doc = json.loads((MANIFESTS / "v2_artifact6_exclusion.json").read_text())
    artifact = set(full) - set(clean)
    assert {full[k]["pair_id"] for k in artifact} == set(artifact_doc["excluded_pairs"])
    task_ids = lambda values: {r["upstream_task_id"] for r in values}
    overlap = task_ids(syn.values()) & task_ids(clean.values())
    artifact_overlap = task_ids(syn.values()) & task_ids(full[k] for k in artifact)
    return {
        "clean": len(clean), "full": len(full), "hard": len(hard), "syn": len(syn),
        "artifact_pairs": sorted(artifact_doc["excluded_pairs"]), "artifact": len(artifact),
        "syn_matches_clean_task": sorted(overlap), "syn_matches_artifact_task": sorted(artifact_overlap),
        "syn_only": sorted(task_ids(syn.values()) - task_ids(full.values())),
        "unique_full_plus_syn_source_aware_designs": len({
            (r["dataset_source"].removesuffix("-Syn"), r["upstream_task_id"])
            for r in (*full.values(), *syn.values())
        }),
        "syn_bug_taxonomy": dict(Counter(r["category"] for r in syn.values() if r["candidate_role"] == "buggy")),
    }


def inspect_cases():
    encoding = tiktoken.get_encoding("o200k_base")
    sim = {r["case_id"]: r for r in json.loads((RESULTS / "simulation_icarus11.json").read_text())}
    cases, by_pair, comment_inventory = [], defaultdict(dict), []
    for row, gold in manifests():
        case_id = row["case_id"]
        spec, rtl = row["specification"], row["candidate_rtl"]
        assert spec.strip() and rtl.strip() and row["filename"] == "design.sv"
        assert digest(spec) == gold["spec_sha256"] and digest(rtl) == gold["candidate_sha256"]
        assert not FORBIDDEN.search(spec + "\n" + rtl)
        assert not any(tag in spec + rtl for tag in ("</specification>", "</rtl>", "</query>", "</example>"))
        comments = [m[0] for m in COMMENT.finditer(rtl) if not m[0].startswith('"')]
        for comment in comments:
            comment_inventory.append({"case_id": case_id, "role": gold["candidate_role"], "comment": comment})
        vendor = sim[case_id]
        label = {"correct": "A", "buggy": "B"}[gold["candidate_role"]]
        record = {
            "id": case_id, "pair_id": row["pair_id"], "source": row["dataset_source"],
            "category": gold["category"], "type": "sequential" if gold["is_sequential"] else "combinational",
            "upstream_task_id": gold["upstream_task_id"], "base_design_id": gold["base_design_id"],
            "label": label, "specification": spec, "rtl": rtl,
            "spec_sha256": digest(spec), "rtl_sha256": digest(rtl),
            "rtl_lines": len(rtl.splitlines()), "rtl_chars": len(rtl),
            "rtl_tokens": len(encoding.encode_ordinary(rtl)), "spec_chars": len(spec),
            "spec_words": len(spec.split()), "spec_tokens": len(encoding.encode_ordinary(spec)),
            "ports": vendor["dut_ports"], "oracle_locations": vendor["oracle_locations"],
            "oracle_sha256": vendor["oracle_sha256"], "official_log_paths": gold["verification"]["log_paths"],
            "official_log_paths_present": [(MANIFESTS.parent / loc.replace("\\", "/")).exists()
                                           for loc in gold["verification"]["log_paths"]],
            "simulation_outcome": vendor["outcome"],
            "source_commit": gold["source_commit"], "comment_count": len(comments),
            "hint_flags": [c for c in comments if HINT.search(c)],
            "spec_hint": HINT.search(spec).group(0) if HINT.search(spec) else None,
        }
        assert label not in by_pair[row["pair_id"]]
        by_pair[row["pair_id"]][label] = record
        cases.append(record)

    for pair_id, pair in by_pair.items():
        assert pair.keys() == {"A", "B"}
        for attr in ("spec_sha256", "upstream_task_id", "base_design_id", "source", "type", "category"):
            assert pair["A"][attr] == pair["B"][attr]
        assert pair["A"]["rtl_sha256"] != pair["B"]["rtl_sha256"]
        if pair_id not in EXCLUSIONS:
            assert pair["A"]["simulation_outcome"] == "pass"
            assert pair["B"]["simulation_outcome"] == "functional_fail"
            assert {tuple(p[1:]) for p in pair["A"]["ports"]} == {tuple(p[1:]) for p in pair["B"]["ports"]}
    dump(RESULTS / "comment_inventory.json", comment_inventory)
    dump(RESULTS / "audited_cases.json", [{k: v for k, v in r.items() if k not in ("rtl", "specification")} for r in cases])
    return cases, by_pair


def families_for(by_pair):
    ids = sorted(by_pair)
    roles = [by_pair[pair_id][role] for pair_id in ids for role in ("A", "B")]
    spec = [specification_body(by_pair[pair_id]["A"]["specification"]) for pair_id in ids]
    code = [rtl_normal(case["rtl"]) for case in roles]

    def scores(strings, ngrams):
        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=ngrams, sublinear_tf=True, lowercase=False)
        return cosine_similarity(vectorizer.fit_transform(strings))
    s_mat, c_mat = scores(spec, (3, 5)), scores(code, (4, 6))
    parent = {pair_id: pair_id for pair_id in ids}

    def root(k):
        while k != parent[k]:
            k = parent[k]
        return k

    def join(a, b):
        a, b = sorted((root(a), root(b)))
        parent[b] = a

    edges = []
    for i, j in combinations(range(len(ids)), 2):
        a, b = ids[i], ids[j]
        spec_score = float(s_mat[i, j])
        code_score = float(c_mat[2*i:2*i+2, 2*j:2*j+2].max())
        exact = (
            spec[i] == spec[j]
            or any(code[2*i + x] == code[2*j + y] for x in (0, 1) for y in (0, 1))
            or (by_pair[a]["A"]["source"], by_pair[a]["A"]["upstream_task_id"])
            == (by_pair[b]["A"]["source"], by_pair[b]["A"]["upstream_task_id"])
        )
        grouped = exact or spec_score >= .80 or code_score >= .84 or (spec_score >= .64 and code_score >= .64)
        if grouped:
            join(a, b)
        if grouped or spec_score >= .66 or code_score >= .72:
            edges.append({"pairs": [a, b], "spec_cosine": round(spec_score, 6),
                          "max_sibling_rtl_cosine": round(code_score, 6), "exact": exact, "join": grouped})
    for family, reason in MANUAL_FAMILIES:
        for a, b in zip(family, family[1:]):
            join(a, b)
            edges.append({"pairs": [a, b], "join": True, "reason": reason})
    groups = defaultdict(list)
    for pair_id in ids:
        groups[root(pair_id)].append(pair_id)
    dump(RESULTS / "similarity_candidates.json", edges)
    return dict(sorted(groups.items())), edges


def stratified_partition(eligible, by_pair):
    # Assign whole families, keeping exact split sizes and minimizing weighted absolute marginal imbalance.
    targets = np.array(list(SPLITS.values()))
    fractions = targets / sum(targets)
    families = list(eligible)
    candidates = [p for family in families for p in eligible[family]]
    pair_length = {p: sum(by_pair[p][l]["rtl_tokens"] for l in ("A", "B")) / 2 for p in candidates}
    bounds = np.quantile(list(pair_length.values()), [.3333333333, .6666666667])
    attributes = {}
    for p in candidates:
        row = by_pair[p]["A"]
        attributes[p] = (f"source_type:{row['source']}:{row['type']}",
                         f"category:{row['category']}", f"length:{np.searchsorted(bounds, pair_length[p], side='right')}")
    factors = sorted({x for vals in attributes.values() for x in vals})
    k, n_family, n_factor = len(SPLITS), len(families), len(factors)
    n_family_vars = n_family * k
    n_factor_vars = n_factor * k
    n_vars = n_family_vars + 2 * n_factor_vars
    matrix = lil_matrix((n_family + k + n_factor_vars + k, n_vars))
    lower = np.zeros(matrix.shape[0])
    upper = np.zeros(matrix.shape[0])
    objective = np.zeros(n_vars)
    rng = np.random.default_rng(SEED)
    objective[:n_family_vars] = rng.random(n_family_vars) * 1e-5
    for i, family in enumerate(families):
        for j in range(k):
            col = k*i+j
            matrix[i, col] = 1
            matrix[n_family+j, col] = len(eligible[family])
            counts = Counter(x for p in eligible[family] for x in attributes[p])
            for t, factor in enumerate(factors):
                matrix[n_family+k+k*t+j, col] = counts[factor]
            if any(by_pair[p]["A"]["source"] == "ChipBench" for p in eligible[family]):
                matrix[n_family+k+n_factor_vars+j, col] = sum(by_pair[p]["A"]["source"] == "ChipBench" for p in eligible[family])
    lower[:n_family] = upper[:n_family] = 1
    lower[n_family:n_family+k] = upper[n_family:n_family+k] = targets
    population = Counter(x for vals in attributes.values() for x in vals)
    for t, factor in enumerate(factors):
        for j in range(k):
            index = k*t+j
            row = n_family+k+index
            positive, negative = n_family_vars+index, n_family_vars+n_factor_vars+index
            matrix[row, positive], matrix[row, negative] = 1, -1
            lower[row] = upper[row] = population[factor] * fractions[j]
            objective[positive] = objective[negative] = {"source_type": 3, "category": 2, "length": 1}[factor.split(":")[0]]
    lower[-k:], upper[-k:] = 1, np.inf
    # Require at least two combinational and at least two sequential demonstration pairs.
    constrained = matrix.toarray()
    comb = np.zeros(n_vars)
    for i, family in enumerate(families):
        comb[k*i] = sum(by_pair[p]["A"]["type"] == "combinational" for p in eligible[family])
    constrained = np.vstack([constrained, comb])
    mins = np.append(lower, 2)
    maxs = np.append(upper, SPLITS["demonstration"]-2)
    variable_max = np.full(n_vars, np.inf)
    variable_max[:n_family_vars] = 1
    integrality = np.zeros(n_vars, dtype=int)
    integrality[:n_family_vars] = 1
    fit = milp(objective, integrality=integrality, bounds=Bounds(np.zeros(n_vars), variable_max),
               constraints=LinearConstraint(constrained, mins, maxs), options={"node_limit": 5000, "mip_rel_gap": .001})
    if fit.x is None:
        raise RuntimeError(fit.message)
    assignments = np.rint(fit.x[:n_family_vars]).reshape(n_family, k)
    assert np.all(assignments.sum(axis=1) == 1)
    split = {name: [] for name in SPLITS}
    for family, row in zip(families, assignments):
        name = list(SPLITS)[np.argmax(row)]
        split[name].extend(eligible[family])
    assert {k: len(v) for k, v in split.items()} == SPLITS
    return {name: sorted(ps) for name, ps in split.items()}, list(bounds), {"status": int(fit.status), "message": fit.message}


def main():
    cases, by_pair = inspect_cases()
    pairs = [v["A"] for v in by_pair.values()]
    families, edges = families_for(by_pair)
    family_of = {p: f for f, ps in families.items() for p in ps}
    eligible = {f: [p for p in ps if p not in EXCLUSIONS] for f, ps in families.items()
                if any(p not in EXCLUSIONS for p in ps)}
    splits, bounds, solver = stratified_partition(eligible, by_pair)
    role_splits = {}
    for split, ids in splits.items():
        role_splits[split] = {"pair_count": len(ids), "family_count": len({family_of[p] for p in ids}),
                              "pairs": [{"pair_id": p, "family": family_of[p], "type": by_pair[p]["A"]["type"],
                                         "source": by_pair[p]["A"]["source"], "category": by_pair[p]["A"]["category"],
                                         "cases": [by_pair[p][role]["id"] for role in ("A", "B")]} for p in ids]}
        print(split, len(ids), Counter((by_pair[p]["A"]["source"], by_pair[p]["A"]["type"]) for p in ids))
    manifest = {"seed": SEED, "source_commit": "981829ed46061adc2a2591f86f5eae5227518cbe",
                "exclusions": EXCLUSIONS, "length_tertiles_pair_mean_o200k_base": bounds,
                "solver": solver, "splits": role_splits}
    dump(RESULTS / "split_manifest.json", manifest)
    duplicate_specs = [{**p, "id": p["pair_id"]} for p in pairs]
    stats = {
        "raw_pairs": len(pairs), "raw_cases": len(cases),
        "sources": dict(Counter(p["source"] for p in pairs)),
        "design_type": dict(Counter(p["type"] for p in pairs)),
        "categories": dict(Counter(p["category"] for p in pairs)),
        "roles": dict(Counter(p["label"] for p in cases)),
        "lengths": {key: describe([p[key] for p in (cases if key.startswith("rtl_") else pairs)])
                    for key in ("rtl_lines", "rtl_chars", "rtl_tokens", "spec_chars", "spec_words", "spec_tokens")},
        "raw_spec_exact_cross_pair": duplicate_groups(duplicate_specs, lambda p: p["spec_sha256"]),
        "spec_body_exact_cross_pair": duplicate_groups(duplicate_specs, lambda p: specification_body(p["specification"])),
        "raw_rtl_exact": duplicate_groups(cases, lambda p: p["rtl_sha256"]),
        "normalized_rtl_exact": duplicate_groups(cases, lambda p: rtl_normal(p["rtl"])),
        "repeated_source_tasks": duplicate_groups(duplicate_specs, lambda p: (p["source"], p["upstream_task_id"])),
        "order_only_port_changes": [p for p,v in by_pair.items() if v["A"]["ports"] != v["B"]["ports"] and p != "P032"],
        "comment_count": sum(p["comment_count"] for p in cases), "comment_cases": sum(p["comment_count"] > 0 for p in cases),
        "hint_comment_cases": [p["id"] for p in cases if p["hint_flags"]],
        "spec_keyword_cases": [{"case": p["id"], "term": p["spec_hint"]} for p in pairs if p["spec_hint"]],
        "families": families, "eligible_family_count": len(eligible),
        "candidate_near_duplicate_edges": len(edges), "tracks": track_relationships(),
    }
    dump(RESULTS / "data_audit.json", stats)
    print("Exact groups", {k: v for k, v in stats.items() if "exact" in k or k == "repeated_source_tasks"})
    print("Multi-design families", {f: ps for f, ps in eligible.items() if len(ps) > 1})


if __name__ == "__main__":
    main()
