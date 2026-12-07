"""Frozen eval runner for the AWS Pack suite (eval_aws_pack v1).

Runs every case in eval/cases_aws_pack.json and scores it against its
frozen expectation, across five categories:

  hybrid_retrieval            BM25-only / kNN-only / hybrid rankings,
                              including the single-mode failures and the
                              hybrid's own documented limits (r03, r07)
  opensearch_api              the OpenSearch-shaped search() contract
  handler_contract            the Lambda-style handlers, driven by
                              synthetic API Gateway proxy events
  training_artefact           the SageMaker-shaped spec + the local
                              run's committed metrics artefact
  grounded_pipeline_opensearch  the full agent on the OpenSearch-shaped
                              retrieval backend

Writes eval/results_aws_pack.json. Exit code 0 only when every case
passes. All local — no AWS service is contacted by any case.

Usage:  .venv/bin/python -m eval.run_eval_aws_pack
"""

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import lambda_handlers  # noqa: E402
from app.agent import NetworkOpsAgent  # noqa: E402
from app.guardrails import Guardrail  # noqa: E402
from app.opensearch_retrieval import OpenSearchRetrieval  # noqa: E402
from app.reranker_training import FEATURES, METRICS_PATH, SPEC_PATH  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parent


def _dotted(payload: dict, key: str):
    cur = payload
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


class AwsPackEval:
    def __init__(self):
        self.backend = OpenSearchRetrieval()
        self.agent = NetworkOpsAgent(kb=self.backend, guardrail=Guardrail())

    # ---- per-kind checkers -------------------------------------------------
    def check_retrieval(self, case: dict) -> list[str]:
        exp = case["expect"]
        failures = []
        tops = {}
        ranks = {}
        for mode in ("bm25", "knn", "hybrid"):
            ranked = self.backend.retrieve(case["query"], top_k=5, mode=mode)
            ids = [c["chunk_id"] for c in ranked]
            tops[mode] = ids[0] if ids else None
            ranks[mode] = ids.index(case["gold_chunk"]) + 1 if case["gold_chunk"] in ids else None
        for mode in ("bm25", "knn", "hybrid"):
            key = f"{mode}_top1"
            if key in exp and tops[mode] != exp[key]:
                failures.append(f"{key}={tops[mode]}, expected {exp[key]}")
        if "hybrid_gold_rank" in exp and ranks["hybrid"] != exp["hybrid_gold_rank"]:
            failures.append(
                f"hybrid_gold_rank={ranks['hybrid']}, expected {exp['hybrid_gold_rank']}")
        return failures

    def check_search_api(self, case: dict) -> list[str]:
        exp = case["expect"]
        failures = []
        resp = self.backend.search(case["body"])
        hits = resp["hits"]["hits"]
        if "hits" in exp and len(hits) != exp["hits"]:
            failures.append(f"hits={len(hits)}, expected {exp['hits']}")
        if "total_value" in exp and resp["hits"]["total"]["value"] != exp["total_value"]:
            failures.append(
                f"total={resp['hits']['total']['value']}, expected {exp['total_value']}")
        if "top_id" in exp and (not hits or hits[0]["_id"] != exp["top_id"]):
            failures.append(f"top_id={hits[0]['_id'] if hits else None}, expected {exp['top_id']}")
        if "all_doc_type" in exp:
            bad = [h["_id"] for h in hits
                   if h["_source"]["metadata"]["doc_type"] != exp["all_doc_type"]]
            if bad:
                failures.append(f"non-{exp['all_doc_type']} hits returned: {bad}")
        return failures

    def check_handler(self, case: dict) -> list[str]:
        exp = case["expect"]
        failures = []
        handler = getattr(lambda_handlers, case["handler"])
        resp = handler(case["event"], None)
        if resp["statusCode"] != exp["status"]:
            failures.append(f"statusCode={resp['statusCode']}, expected {exp['status']}")
            return failures
        body = json.loads(resp["body"])
        for key, want in exp.get("body", {}).items():
            if key == "answer_contains":
                answer = body.get("answer", "")
                if not isinstance(answer, str) or want not in answer:
                    failures.append(f"body.answer does not contain {want!r}")
                continue
            got = _dotted(body, key)
            if got != want:
                failures.append(f"body.{key}={got!r}, expected {want!r}")
        return failures

    def check_training(self, case: dict) -> list[str]:
        exp = case["expect"]
        failures = []
        spec = json.loads(SPEC_PATH.read_text())
        if case["kind"] == "training_spec":
            job = spec.get("CreateTrainingJob", {})
            for key in exp.get("spec_required_job_keys", []):
                if key not in job:
                    failures.append(f"spec CreateTrainingJob missing key {key}")
            if "spec_job_name" in exp and job.get("TrainingJobName") != exp["spec_job_name"]:
                failures.append(f"TrainingJobName={job.get('TrainingJobName')}")
            endpoint = spec.get("CreateEndpointConfig", {})
            if "endpoint_config_name" in exp and \
                    endpoint.get("EndpointConfigName") != exp["endpoint_config_name"]:
                failures.append(f"EndpointConfigName={endpoint.get('EndpointConfigName')}")
            execution = spec.get("_execution", {})
            if "submitted_to_sagemaker" in exp and \
                    execution.get("executed_on_sagemaker") != exp["submitted_to_sagemaker"]:
                failures.append("spec _execution.executed_on_sagemaker mismatch")
            if "instance_type" in exp and \
                    job.get("ResourceConfig", {}).get("InstanceType") != exp["instance_type"]:
                failures.append("ResourceConfig.InstanceType is not the local placeholder")
            if "role_arn_prefix" in exp and \
                    not str(job.get("RoleArn", "")).startswith(exp["role_arn_prefix"]):
                failures.append("RoleArn is not a local placeholder")
            if "s3_uri_prefix" in exp:
                for channel in job.get("InputDataConfig", []):
                    uri = channel["DataSource"]["S3DataSource"]["S3Uri"]
                    if not uri.startswith(exp["s3_uri_prefix"]):
                        failures.append(f"channel S3Uri not local: {uri}")
            return failures
        metrics = json.loads(METRICS_PATH.read_text())
        dataset = metrics["dataset"]
        if exp.get("spec_sha256_matches"):
            actual = hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest()
            if metrics["spec"]["sha256"] != actual:
                failures.append("metrics spec.sha256 does not match the spec file")
        if exp.get("train_plus_validation_equals_total"):
            if dataset["train_queries"] + dataset["validation_queries"] != dataset["queries_total"]:
                failures.append("train + validation != queries_total")
        if "queries_total" in exp and dataset["queries_total"] != exp["queries_total"]:
            failures.append(f"queries_total={dataset['queries_total']}")
        if exp.get("weights_cover_features"):
            if set(metrics["weights"]) != set(FEATURES) | {"bias"}:
                failures.append("weights do not cover exactly the feature set + bias")
        validation = metrics["validation"]
        for key, prefix in (("reranker_hit_at_1", "reranker"), ("reranker_mrr", "reranker"),
                            ("baseline_hit_at_1", "hybrid_rrf_baseline"),
                            ("baseline_mrr", "hybrid_rrf_baseline")):
            if key in exp:
                metric = "hit_at_1" if key.endswith("hit_at_1") else "mrr"
                got = validation[prefix][metric]
                if got != exp[key]:
                    failures.append(f"validation.{prefix}.{metric}={got}, expected {exp[key]}")
        if "validation_queries" in exp and \
                validation["reranker"]["queries"] != exp["validation_queries"]:
            failures.append("validation query count mismatch")
        return failures

    def check_pipeline(self, case: dict) -> list[str]:
        exp = case["expect"]
        failures = []
        result = self.agent.ask(case["question"])
        if result["refused"] != exp["refused"]:
            failures.append(f"refused={result['refused']} (reason={result['reason']}), "
                            f"expected {exp['refused']}")
        if "reason" in exp and result["reason"] != exp["reason"]:
            failures.append(f"reason={result['reason']}, expected {exp['reason']}")
        for needle in exp.get("must_contain", []):
            if needle not in result["answer"]:
                failures.append(f"answer missing {needle!r}")
        if "cite_any_of" in exp:
            cited = {c["doc_id"] for c in result["citations"]}
            if not cited & set(exp["cite_any_of"]):
                failures.append(f"expected a citation of {exp['cite_any_of']}, got {sorted(cited)}")
        return failures

    def check(self, case: dict) -> list[str]:
        kind = case["kind"]
        if kind == "retrieval_modes":
            return self.check_retrieval(case)
        if kind == "search_api":
            return self.check_search_api(case)
        if kind == "handler":
            return self.check_handler(case)
        if kind in ("training_spec", "training_metrics"):
            return self.check_training(case)
        if kind == "pipeline":
            return self.check_pipeline(case)
        return [f"unknown case kind: {kind}"]


def main() -> int:
    data = json.loads((EVAL_DIR / "cases_aws_pack.json").read_text())
    runner = AwsPackEval()
    by_category: dict[str, list[bool]] = defaultdict(list)
    rows = []
    for case in data["cases"]:
        failures = runner.check(case)
        ok = not failures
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
    print(f"\nTOTAL: {passed}/{total}")
    (EVAL_DIR / "results_aws_pack.json").write_text(json.dumps(
        {"suite": "eval_aws_pack", "version": data["version"],
         "total": total, "passed": passed,
         "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_category.items())},
         "cases": rows}, indent=2) + "\n")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
