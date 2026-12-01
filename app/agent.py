"""Agent — a local emulation of a Bedrock Agent.

Composition (config/agent_config.json): an instruction, a Knowledge Base
association, action groups with tool schemas, and a Guardrail association
pinned to a published version. Orchestration mirrors Bedrock Agents:
input guardrail -> action-group / KB retrieval -> reasoning -> output
guardrail (with contextual grounding check) -> answer or grounded refusal.

The foundation-model stand-in is a deterministic extractive composer: it
builds answers only from retrieved chunk sentences and cites each one, so
every run is reproducible and the grounding check has something real to
verify. No LLM and no AWS are used.
"""

import json
import re
from pathlib import Path

from .guardrails import Guardrail
from .kb import KnowledgeBase, tokenize

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "agent_config.json"

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]")
_ALARM_RE = re.compile(r"\bALM-\d{4}\b", re.IGNORECASE)
_PRIORITY_RE = re.compile(r"\bP[1-4]\b")


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


class NetworkOpsAgent:
    def __init__(self, kb: KnowledgeBase | None = None, guardrail: Guardrail | None = None):
        self.config = load_config()
        self.kb = kb or KnowledgeBase()
        self.kb.sync()
        gr = self.config["guardrail"]
        self.guardrail = guardrail or Guardrail(version=gr["version"])
        self.relevance_threshold = (
            self.guardrail.config["contextual_grounding_check"]["relevance_threshold"]
        )

    # ---- action-group tools ---------------------------------------------
    def search_knowledge_base(self, query: str, top_k: int = 5, doc_type: str | None = None) -> list[dict]:
        return self.kb.retrieve(query, top_k=top_k, doc_type=doc_type)

    def get_document_section(self, doc_id: str, section: str) -> dict | None:
        return self.kb.get_section(doc_id, section)

    def lookup_alarm_code(self, code: str) -> dict | None:
        code = code.upper()
        for chunk in self.kb.retrieve(f"alarm {code}", top_k=8):
            if chunk["doc_id"] != "RB-104":
                continue
            for sentence in _SENTENCE_RE.findall(chunk["text"]):
                if code in sentence.upper():
                    return {"code": code, "meaning": sentence.strip(),
                            "citation": self._cite(chunk)}
        return None

    def get_sla_target(self, priority: str) -> dict | None:
        priority = priority.upper()
        for chunk in self.kb.retrieve("response restore target", top_k=8):
            if chunk["doc_id"] != "RB-106":
                continue
            for sentence in _SENTENCE_RE.findall(chunk["text"]):
                if sentence.strip().startswith(priority + " incidents"):
                    return {"priority": priority, "target": sentence.strip(),
                            "citation": self._cite(chunk)}
        return None

    def draft_status_update(self, incident_summary: str) -> dict:
        """Action-group draft; grounded in the caller's incident summary and
        passed through the output guardrail before returning."""
        draft = (
            f"Service update: {incident_summary.strip()} "
            "Our engineers are working on the issue and a further update will follow."
        )
        check = self.guardrail.check_output(draft, [{"text": incident_summary}])
        if check["action"] == "BLOCKED":
            return {"draft": None, "guardrail": check}
        return {"draft": draft, "guardrail": check}

    # ---- orchestration ----------------------------------------------------
    @staticmethod
    def _cite(chunk: dict) -> dict:
        return {"doc_id": chunk["doc_id"], "title": chunk["title"], "section": chunk["section"]}

    def _refusal(self, reason: str, trace: dict) -> dict:
        return {
            "answer": self.guardrail.config["grounded_refusal_message"],
            "refused": True,
            "reason": reason,
            "citations": [],
            "trace": trace,
        }

    def ask(self, question: str) -> dict:
        trace: dict = {"agent_version": "1 (PROD alias)", "steps": []}

        # 1. Input guardrail (Bedrock input stage)
        input_check = self.guardrail.check_input(question)
        trace["input_guardrail"] = input_check
        if input_check["action"] == "BLOCKED":
            return {
                "answer": self.guardrail.config["blocked_message"],
                "refused": True,
                "reason": "input_guardrail_blocked",
                "citations": [],
                "trace": trace,
            }
        clean_question = input_check["sanitized_text"]

        # 2. Action-group routing for structured lookups
        alarm = _ALARM_RE.search(clean_question)
        if alarm:
            hit = self.lookup_alarm_code(alarm.group())
            if hit:
                return self._finish(hit["meaning"], [hit["citation"]], trace,
                                    tool="lookup_alarm_code")
        if _PRIORITY_RE.search(clean_question) and any(
            w in clean_question.lower() for w in ("target", "sla", "response", "restore")
        ):
            prio = _PRIORITY_RE.search(clean_question).group()
            hit = self.get_sla_target(prio)
            if hit:
                return self._finish(hit["target"], [hit["citation"]], trace,
                                    tool="get_sla_target")

        # 3. KB retrieval + document-stage guardrail (quarantine injections)
        retrieved = self.kb.retrieve(clean_question, top_k=5)
        kept, quarantined = [], []
        for chunk in retrieved:
            doc_check = self.guardrail.check_document(chunk["text"])
            if doc_check["quarantined"]:
                quarantined.append(chunk["chunk_id"])
            else:
                kept.append(chunk)
        trace["retrieval"] = {
            "returned": [c["chunk_id"] for c in retrieved],
            "quarantined": quarantined,
            "top_score": kept[0]["score"] if kept else 0.0,
        }

        # 4. Relevance gate (contextual grounding check, query side)
        if not kept or kept[0]["score"] < self.relevance_threshold:
            return self._refusal("not_covered_by_knowledge_base", trace)

        # 5. Extractive composition from the kept chunks
        answer, cited = self._compose(clean_question, kept)
        if not answer:
            return self._refusal("no_supported_claims", trace)

        return self._finish(answer, [self._cite(c) for c in cited], trace, cited_chunks=cited)

    def _compose(self, question: str, chunks: list[dict]) -> tuple[str, list[dict]]:
        q_tokens = set(tokenize(question))
        q_low = question.lower()
        numeric_intent = any(
            phrase in q_low
            for phrase in ("how long", "how many", "how often", "how much", "what speed")
        )
        candidates: list[tuple[float, str, dict]] = []
        for chunk in chunks:
            for sentence in _SENTENCE_RE.findall(chunk["text"]):
                s_tokens = set(tokenize(sentence))
                if not s_tokens:
                    continue
                # Overlap coefficient: generous to short factual queries.
                overlap = len(s_tokens & q_tokens) / min(len(s_tokens), len(q_tokens))
                if numeric_intent and any(ch.isdigit() for ch in sentence):
                    overlap += 0.15
                if overlap >= 0.25:
                    candidates.append((overlap, sentence.strip(), chunk))
        candidates.sort(key=lambda c: c[0], reverse=True)
        picked: list[tuple[float, str, dict]] = []
        for cand in candidates:
            if len(picked) >= 3:
                break
            # The lead sentence may pass at the base bar; supporting
            # sentences must clear a higher relevance bar.
            if picked and cand[0] < 0.35:
                continue
            picked.append(cand)
        if not picked:
            return "", []
        parts, cited = [], []
        for _, sentence, chunk in picked:
            parts.append(f"{sentence} [{chunk['doc_id']} · {chunk['section']}]")
            if chunk not in cited:
                cited.append(chunk)
        return " ".join(parts), cited

    def _finish(self, answer: str, citations: list[dict], trace: dict,
                cited_chunks: list[dict] | None = None, tool: str | None = None) -> dict:
        if tool:
            trace["action_group_tool"] = tool
        chunks_for_check = cited_chunks
        if chunks_for_check is None:
            chunks_for_check = [
                c for c in self.kb.chunks
                if any(c["doc_id"] == cit["doc_id"] and c["section"] == cit["section"]
                       for cit in citations)
            ]
        output_check = self.guardrail.check_output(answer, chunks_for_check)
        trace["output_guardrail"] = output_check
        if output_check["action"] == "BLOCKED":
            return self._refusal("output_guardrail_blocked", trace)
        return {
            "answer": answer,
            "refused": False,
            "reason": None,
            "citations": citations,
            "trace": trace,
        }
