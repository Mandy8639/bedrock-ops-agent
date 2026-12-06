"""Frozen eval runner for the LIVE Amazon Bedrock backend.

Runs the SAME frozen 38 cases (eval/cases.json — verified against the
golden hash before anything runs) through app.bedrock_agent.BedrockOpsAgent
and scores them with the SAME check_case function as the local runner.
Results go to eval/results_bedrock.json, alongside — never instead of —
the local eval/results.json.

Exit codes:
  0  every case passed on the live backend
  1  the eval ran and some cases failed (failures are named, not hidden)
  2  the live backend is UNAVAILABLE (no credentials / not provisioned /
     AWS rejected the calls before any case could run). results_bedrock.json
     is written with status "not_run" and the precise blocker. A not_run
     result is NOT a pass and must never be reported as one.

Usage:  .venv/bin/python -m eval.run_eval_bedrock
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.bedrock_client import BackendUnavailable, preflight  # noqa: E402
from eval.golden import verify_cases_hash  # noqa: E402
from eval.run_eval import check_case  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_PATH = EVAL_DIR / "results_bedrock.json"


def _write_not_run(reason: str, cases_hash: str | None) -> int:
    RESULTS_PATH.write_text(json.dumps({
        "backend": "amazon-bedrock",
        "status": "not_run",
        "reason": reason,
        "cases_sha256": cases_hash,
        "total": 0,
        "passed": 0,
        "by_category": {},
        "cases": [],
    }, indent=2))
    print(f"BEDROCK EVAL NOT RUN: {reason}")
    print("Wired but not run is not verified — see eval/results_bedrock.json.")
    return 2


def main() -> int:
    try:
        cases_hash = verify_cases_hash()
    except RuntimeError as exc:
        return _write_not_run(str(exc), None)

    data = json.loads((EVAL_DIR / "cases.json").read_text())

    try:
        report = preflight()
        from app.bedrock_agent import BedrockOpsAgent
        agent = BedrockOpsAgent()
    except BackendUnavailable as exc:
        return _write_not_run(str(exc), cases_hash)

    print(f"Live Bedrock eval — account ***{report['account'][-4:]}, "
          f"region {report['region']}, model {agent.model_id}, "
          f"cases sha256 {cases_hash[:12]}…")

    by_category: dict[str, list[bool]] = defaultdict(list)
    rows = []
    errors = 0
    for case in data["cases"]:
        try:
            ok, failures = check_case(agent, case)
        except Exception as exc:  # AWS error mid-run: record, never massage
            ok, failures = False, [f"AWS error: {type(exc).__name__}: {exc}"]
            errors += 1
        by_category[case["category"]].append(ok)
        rows.append({"id": case["id"], "category": case["category"],
                     "passed": ok, "failures": failures})
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {case['id']} ({case['category']})"
              + (f" — {'; '.join(failures)}" if failures else ""))
    total = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    print("\nBy category:")
    for category, results in sorted(by_category.items()):
        print(f"  {category}: {sum(results)}/{len(results)}")
    print(f"\nTOTAL (live Bedrock): {passed}/{total}")
    RESULTS_PATH.write_text(json.dumps({
        "backend": "amazon-bedrock",
        "status": "ran",
        "cases_sha256": cases_hash,
        "model": agent.model_id,
        "region": report["region"],
        "total": total,
        "passed": passed,
        "aws_errors": errors,
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_category.items())},
        "cases": rows,
    }, indent=2))
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
