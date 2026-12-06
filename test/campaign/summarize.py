"""Aggregate the raw campaign results into test/results/summary.json.

Every figure of chapter 6 comes from this file. Exclusion rule for the
latency benchmark: a sample is excluded when the server log shows that the
language model was unavailable during that request (HTTP 402 quota error);
excluded samples are listed explicitly.
"""

from __future__ import annotations

import csv
import json
import statistics as st
import xml.etree.ElementTree as ET
from collections import Counter

from common import RESULTS, save_json


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def stats(values):
    return {"n": len(values), "p50": percentile(values, 50),
            "p95": percentile(values, 95), "mean": st.fmean(values),
            "min": min(values), "max": max(values)} if values else {"n": 0}


def junit(name):
    root = ET.parse(RESULTS / name).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    return {k: int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")} | {
        "time_s": float(suite.get("time", 0))}


def main():
    gen = load("generation_evaluation.json")
    questions = [q for s in gen["sessions"] for q in s["questions"]]
    evaluations = [e for s in gen["sessions"] for e in s["evaluations"]]
    q_checks = {k: sum(bool(q[k]) for q in questions) for k in
                ("non_empty", "length_ok", "no_backslash",
                 "concepts_in_whitelist", "not_repeated")}
    confusion = {p: dict(Counter(e["result"] for e in evaluations
                                 if e["profile"] == p))
                 for p in ("weak", "mastered")}
    timings = {k: stats([s["timings_s"][k] for s in gen["sessions"]])
               for k in gen["sessions"][0]["timings_s"]}

    # Latency benchmark (serial); last process_event sample excluded:
    # it ran while the LLM quota was exhausted (see server log).
    rows = list(csv.DictReader(open(RESULTS / "benchmark_c1.csv", encoding="utf-8")))
    by_op = {}
    for row in rows:
        by_op.setdefault(row["operation"], []).append(float(row["client_s"]))
    excluded = {"process_event": [len(by_op["process_event"]) - 1]}
    latency = {}
    for op, values in by_op.items():
        kept = [v for i, v in enumerate(values) if i not in excluded.get(op, [])]
        latency[op] = stats(kept)
        latency[op]["excluded_samples"] = [values[i] for i in excluded.get(op, [])]

    api = load("api_campaign.json")
    api_records = [r for r in api["records"] if r["id"] != "SETUP"]

    summary = {
        "generation": {"sessions": len(gen["sessions"]),
                       "questions": len(questions), "checks": q_checks,
                       "planner_origin": dict(Counter(q["planner_generated_by"] for q in questions)),
                       "recommendation_origin": dict(Counter(
                           src for q in questions for src in q["recommendation_sources"])),
                       "question_length": stats([q["length"] for q in questions]),
                       "explanation_chars": stats([q["explanation_chars"] for q in questions]),
                       "key_points": stats([q["key_points"] for q in questions]),
                       "primary_concepts": sorted({q["primary_concept"] for q in questions})},
        "evaluation": {"n": len(evaluations), "confusion": confusion,
                       "decisions": dict(Counter(e["decision"] for e in evaluations)),
                       "llm_proposals": dict(Counter(str(e["llm_next_step"]) for e in evaluations)),
                       "records": [{k: e[k] for k in ("profile", "result", "response_score",
                                                      "mastery_before", "mastery_after")}
                                   for e in evaluations]},
        "timings_in_process": timings,
        "bkt_checks": load("bkt_checks.json")["checks"],
        "adaptation": load("adaptation_memory.json")["scenarios"],
        "api": {"passed": sum(r["passed"] for r in api_records),
                "total": len(api_records),
                "records": [{k: r[k] for k in ("id", "name", "expected", "observed", "passed")}
                            for r in api_records]},
        "latency_serial": latency,
        "junit_unit_integration": junit("unit_integration.xml"),
        "junit_api_campaign": junit("api_campaign.xml"),
        "defects": load("defects.json")["defects"],
        "environment": load("env.json"),
    }
    save_json("summary.json", summary)
    print(json.dumps({k: summary[k] for k in (
        "api", "latency_serial", "junit_unit_integration", "junit_api_campaign")},
        ensure_ascii=False, indent=1, default=str)[:3000])
    print(json.dumps(summary["generation"], ensure_ascii=False, indent=1))
    print(json.dumps(summary["evaluation"]["confusion"], ensure_ascii=False))
    print(json.dumps(summary["timings_in_process"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
