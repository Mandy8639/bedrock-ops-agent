"""Retrieval comparison: existing KB backend vs the OpenSearch-shaped one.

Runs the frozen corpus questions (every eval/cases.json case that carries
a cite_doc expectation — the grounded/alarm/SLA questions) through
four retrieval modes and both grounded pipelines, and records the result
in eval/retrieval_comparison.json:

  retrieval   hit@1 / hit@5 per mode, where a hit means a chunk from the
              expected document containing the expected fact string is in
              the top-k (fact-based, so a fact stated in two documents is
              not scored as a miss for ranking the other one first at the
              chunk level — the doc must still match the frozen citation);
  pipelines   the full agent (guardrails, composition, grounding check)
              on the KB backend vs the OpenSearch-shaped backend: how many
              of them it answered, how many carried the frozen citation,
              mean output groundedness, and each backend's score on the
              full frozen 38-case set.

Everything is deterministic and local. The OpenSearch-shaped modes are
the in-process stand-in (app/opensearch_retrieval.py), not a cluster.

Usage:  .venv/bin/python scripts/compare_retrieval.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.agent import NetworkOpsAgent  # noqa: E402
from app.guardrails import Guardrail  # noqa: E402
from app.kb import KnowledgeBase  # noqa: E402
from app.opensearch_retrieval import OpenSearchRetrieval  # noqa: E402
from eval.run_eval import check_case  # noqa: E402

OUT_PATH = ROOT / "eval" / "retrieval_comparison.json"


def _hit(chunks: list[dict], doc: str, needle: str) -> bool:
    return any(c["doc_id"] == doc and needle in c["text"] for c in chunks)


def main() -> int:
    cases = json.loads((ROOT / "eval" / "cases.json").read_text())["cases"]
    questions = [c for c in cases if "cite_doc" in c.get("expect", {})]

    kb = KnowledgeBase()
    kb.sync()
    osr = OpenSearchRetrieval(kb=kb)

    modes = {
        "kb_existing_hybrid": lambda q, k: kb.retrieve(q, top_k=k),
        "opensearch_hybrid": lambda q, k: osr.retrieve(q, top_k=k, mode="hybrid"),
        "opensearch_bm25_only": lambda q, k: osr.retrieve(q, top_k=k, mode="bm25"),
        "opensearch_knn_only": lambda q, k: osr.retrieve(q, top_k=k, mode="knn"),
    }
    retrieval: dict[str, dict] = {}
    for name, fn in modes.items():
        hit1 = hit5 = 0
        for case in questions:
            doc = case["expect"]["cite_doc"]
            needle = case["expect"]["must_contain"][0]
            top = fn(case["question"], 5)
            hit1 += _hit(top[:1], doc, needle)
            hit5 += _hit(top, doc, needle)
        retrieval[name] = {
            "questions": len(questions),
            "hit_at_1": round(hit1 / len(questions), 4),
            "hit_at_5": round(hit5 / len(questions), 4),
            "hit_at_1_count": f"{hit1}/{len(questions)}",
            "hit_at_5_count": f"{hit5}/{len(questions)}",
        }

    def _pipeline(backend, label: str) -> dict:
        agent = NetworkOpsAgent(kb=backend, guardrail=Guardrail())
        answered = cited = 0
        groundedness: list[float] = []
        for case in questions:
            result = agent.ask(case["question"])
            if not result["refused"]:
                answered += 1
            if case["expect"]["cite_doc"] in {c["doc_id"] for c in result["citations"]}:
                cited += 1
            g = result["trace"].get("output_guardrail", {}).get("groundedness")
            if g is not None:
                groundedness.append(g)
        frozen_passed = sum(
            1 for case in cases if check_case(agent, case)[0]
        )
        return {
            "backend": label,
            "questions": len(questions),
            "answered": answered,
            "citation_correct": cited,
            "mean_groundedness": round(sum(groundedness) / len(groundedness), 4)
            if groundedness else None,
            "frozen_38_passed": frozen_passed,
            "frozen_38_total": len(cases),
        }

    pipelines = [
        _pipeline(kb, "kb_existing"),
        _pipeline(osr, "opensearch_shaped"),
    ]

    artefact = {
        "artefact": "eval/retrieval_comparison.json",
        "generated_by": "scripts/compare_retrieval.py",
        "questions": "the eval/cases.json cases with a cite_doc expectation (22)",
        "hit_definition": "a top-k chunk from the expected document whose text "
                          "contains the case's first must_contain string",
        "retrieval": retrieval,
        "pipelines": pipelines,
        "note": "Local backends only: the KB hybrid and the OpenSearch-shaped "
                "stand-in. No OpenSearch cluster and no AWS service was contacted.",
    }
    OUT_PATH.write_text(json.dumps(artefact, indent=2, sort_keys=True) + "\n")

    print(f"{'mode':24s} {'hit@1':>14s} {'hit@5':>14s}")
    for name, r in retrieval.items():
        print(f"{name:24s} {r['hit_at_1_count']:>14s} {r['hit_at_5_count']:>14s}")
    for p in pipelines:
        print(f"pipeline {p['backend']}: answered {p['answered']}/{p['questions']}, "
              f"citations {p['citation_correct']}/{p['questions']}, "
              f"mean groundedness {p['mean_groundedness']}, "
              f"frozen set {p['frozen_38_passed']}/{p['frozen_38_total']}")
    print(f"wrote {OUT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
