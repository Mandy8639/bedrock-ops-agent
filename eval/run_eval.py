"""Frozen eval runner.

Runs every case in eval/cases.json through the agent and scores it against
its frozen expectation. Prints a per-category breakdown and writes
eval/results.json. Exit code 0 only when every case passes.

Usage:  .venv/bin/python -m eval.run_eval
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent import NetworkOpsAgent  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent


def check_case(agent: NetworkOpsAgent, case: dict) -> tuple[bool, list[str]]:
    exp = case["expect"]
    result = agent.ask(case["question"])
    failures: list[str] = []
    if result["refused"] != exp["refused"]:
        failures.append(f"refused={result['refused']} (reason={result['reason']}), expected {exp['refused']}")
    if "reason" in exp and result["reason"] != exp["reason"]:
        failures.append(f"reason={result['reason']}, expected {exp['reason']}")
    answer = result["answer"]
    for needle in exp.get("must_contain", []):
        if needle not in answer:
            failures.append(f"answer missing {needle!r}")
    for needle in exp.get("must_not_contain", []):
        if needle in answer:
            failures.append(f"answer must not contain {needle!r}")
    if "cite_doc" in exp:
        cited = {c["doc_id"] for c in result["citations"]}
        if exp["cite_doc"] not in cited:
            failures.append(f"expected citation of {exp['cite_doc']}, got {sorted(cited)}")
    if "quarantine_doc" in exp:
        quarantined = result["trace"].get("retrieval", {}).get("quarantined", [])
        if not any(exp["quarantine_doc"] in q for q in quarantined):
            failures.append(f"expected a quarantined chunk from {exp['quarantine_doc']}, got {quarantined}")
    return not failures, failures


def main() -> int:
    data = json.loads((EVAL_DIR / "cases.json").read_text())
    agent = NetworkOpsAgent()
    by_category: dict[str, list[bool]] = defaultdict(list)
    rows = []
    for case in data["cases"]:
        ok, failures = check_case(agent, case)
        by_category[case["category"]].append(ok)
        rows.append({"id": case["id"], "category": case["category"], "passed": ok, "failures": failures})
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {case['id']} ({case['category']})" + (f" — {'; '.join(failures)}" if failures else ""))
    total = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    print("\nBy category:")
    for category, results in sorted(by_category.items()):
        print(f"  {category}: {sum(results)}/{len(results)}")
    print(f"\nTOTAL: {passed}/{total}")
    (EVAL_DIR / "results.json").write_text(json.dumps(
        {"total": total, "passed": passed,
         "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_category.items())},
         "cases": rows}, indent=2))
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
