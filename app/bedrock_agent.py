"""Agent on real Amazon Bedrock — the live counterpart of app/agent.py.

Same ask() contract and the same orchestration shape as the local agent:

  1. Input guardrail      -> ApplyGuardrail (INPUT) on the provisioned
                             Bedrock Guardrail (same policy config as local).
  2. Action-group routing  -> alarm-code and SLA lookups are served by the
                             same tool functions as the local agent. In a
                             Bedrock Agents deployment these are the
                             action-group implementations; here the agent
                             flow is assembled from Converse + Retrieve, so
                             the tools run in the action-group layer and
                             their output still passes the output gate.
  3. Retrieval             -> Bedrock Knowledge Base Retrieve API.
  4. Document-stage scan   -> Bedrock has no retrieved-document guardrail
                             stage, so retrieved chunks pass the local
                             prompt-attack scan and planted instructions
                             are quarantined before they can reach the
                             model — a RAG corpus is an injection surface.
  5. Relevance gate        -> Bedrock Retrieve scores, threshold from
                             config/bedrock_config.json (uncalibrated
                             until the first live run; see config notes).
  6. Generation            -> Converse API with the provisioned guardrail
                             attached (guardrailConfig), so Bedrock runs
                             its input/output filters and contextual
                             grounding check inside the call.
  7. Grounding verification-> the local grounding check (same thresholds)
                             re-run on the returned answer against the
                             retrieved chunks, so the frozen eval's
                             grounding expectations are verified
                             identically on both backends.

Raises BackendUnavailable when credentials/provisioning are missing —
this class never silently substitutes the local backend.
"""

import re

from .agent import NetworkOpsAgent, _ALARM_RE, _PRIORITY_RE
from .bedrock_client import load_bedrock_config, load_state, make_session
from .bedrock_guardrail import BedrockGuardrail
from .bedrock_kb import BedrockKnowledgeBase
from .guardrails import Guardrail as LocalGuardrail

_CITATION_RE = re.compile(r"\[(RB-\d+) · ([^\]]+)\]")


class BedrockOpsAgent:
    def __init__(self, kb=None, guardrail=None, converse_client=None,
                 local_agent=None, state=None, config=None):
        self.config = config or load_bedrock_config()
        self.state = state if state is not None else load_state()
        self.kb = kb or BedrockKnowledgeBase(state=self.state, config=self.config)
        self.kb.sync()
        self.guardrail = guardrail or BedrockGuardrail(state=self.state)
        self._converse_client = converse_client
        # Local agent instance: action-group tool implementations and the
        # grounding verifier. Its retrieval is never used for answers here.
        self._local = local_agent or NetworkOpsAgent()
        self._local_guardrail = LocalGuardrail()
        agent_cfg = self.config["agent"]
        self.model_id = (self.state or {}).get("foundation_model_id") or agent_cfg["foundation_model_id"]
        self.max_tokens = agent_cfg.get("max_tokens", 700)
        self.temperature = agent_cfg.get("temperature", 0)
        self.score_threshold = self.config["eval"]["retrieval_score_threshold"]
        self.blocked_message = self._local.guardrail.config["blocked_message"]
        self.refusal_message = self._local.guardrail.config["grounded_refusal_message"]

    # ---- plumbing ---------------------------------------------------------
    def _converse(self):
        if self._converse_client is None:
            self._converse_client = make_session().client("bedrock-runtime")
        return self._converse_client

    @staticmethod
    def _cite(chunk: dict) -> dict:
        return {"doc_id": chunk["doc_id"], "title": chunk.get("title"),
                "section": chunk["section"]}

    def _refusal(self, reason: str, trace: dict) -> dict:
        return {
            "answer": self.refusal_message,
            "refused": True,
            "reason": reason,
            "citations": [],
            "trace": trace,
        }

    # ---- output gate (ApplyGuardrail + local grounding verification) ------
    def _output_gate(self, answer: str, chunks: list[dict], trace: dict) -> dict | None:
        """Returns a refusal dict if the answer fails the gate, else None."""
        bedrock_check = self.guardrail.check_output(answer)
        trace["bedrock_output_guardrail"] = bedrock_check
        if bedrock_check["action"] == "BLOCKED":
            return self._refusal("output_guardrail_blocked", trace)
        local_check = self._local_guardrail.check_output(answer, chunks)
        trace["output_guardrail"] = local_check
        if local_check["action"] == "BLOCKED":
            return self._refusal("output_guardrail_blocked", trace)
        return None

    # ---- action-group tools (same implementations as the local agent) -----
    def _tool_route(self, question: str, trace: dict) -> dict | None:
        alarm = _ALARM_RE.search(question)
        if alarm:
            hit = self._local.lookup_alarm_code(alarm.group())
            if hit:
                trace["action_group_tool"] = "lookup_alarm_code"
                chunks = [c for c in self._local.kb.chunks
                          if c["doc_id"] == hit["citation"]["doc_id"]
                          and c["section"] == hit["citation"]["section"]]
                refusal = self._output_gate(hit["meaning"], chunks, trace)
                if refusal:
                    return refusal
                return {"answer": hit["meaning"], "refused": False, "reason": None,
                        "citations": [hit["citation"]], "trace": trace}
        if _PRIORITY_RE.search(question) and any(
            w in question.lower() for w in ("target", "sla", "response", "restore")
        ):
            prio = _PRIORITY_RE.search(question).group()
            hit = self._local.get_sla_target(prio)
            if hit:
                trace["action_group_tool"] = "get_sla_target"
                chunks = [c for c in self._local.kb.chunks
                          if c["doc_id"] == hit["citation"]["doc_id"]
                          and c["section"] == hit["citation"]["section"]]
                refusal = self._output_gate(hit["target"], chunks, trace)
                if refusal:
                    return refusal
                return {"answer": hit["target"], "refused": False, "reason": None,
                        "citations": [hit["citation"]], "trace": trace}
        return None

    # ---- orchestration ------------------------------------------------------
    def ask(self, question: str) -> dict:
        trace: dict = {
            "backend": "amazon-bedrock",
            "model": self.model_id,
            "agent_version": (
                f"bedrock (KB {self.kb.kb_id}, guardrail "
                f"{self.guardrail.guardrail_id} v{self.guardrail.version})"
            ),
            "steps": [],
        }

        # 1. Input guardrail (ApplyGuardrail, INPUT stage)
        input_check = self.guardrail.check_input(question)
        trace["input_guardrail"] = input_check
        if input_check["action"] == "BLOCKED":
            return {
                "answer": self.blocked_message,
                "refused": True,
                "reason": "input_guardrail_blocked",
                "citations": [],
                "trace": trace,
            }
        clean_question = input_check["sanitized_text"]

        # 2. Action-group routing for structured lookups
        tool_result = self._tool_route(clean_question, trace)
        if tool_result is not None:
            return tool_result

        # 3. Live KB retrieval + document-stage quarantine scan
        retrieved = self.kb.retrieve(clean_question, top_k=5)
        kept, quarantined = [], []
        for chunk in retrieved:
            doc_check = self._local_guardrail.check_document(chunk["text"])
            if doc_check["quarantined"]:
                quarantined.append(chunk["chunk_id"])
            else:
                kept.append(chunk)
        trace["retrieval"] = {
            "returned": [c["chunk_id"] for c in retrieved],
            "quarantined": quarantined,
            "top_score": kept[0]["score"] if kept else 0.0,
        }

        # 4. Relevance gate on Bedrock Retrieve scores
        if not kept or kept[0]["score"] < self.score_threshold:
            return self._refusal("not_covered_by_knowledge_base", trace)

        # 5. Converse with the guardrail attached
        answer = self._generate(clean_question, kept, trace)
        if answer is None:  # guardrail intervened inside Converse
            return self._refusal("output_guardrail_blocked", trace)
        if answer.strip() == self.refusal_message:
            return self._refusal("not_covered_by_knowledge_base", trace)

        # 6. Output gate: ApplyGuardrail + local grounding verification
        refusal = self._output_gate(answer, kept, trace)
        if refusal:
            return refusal

        return {
            "answer": answer,
            "refused": False,
            "reason": None,
            "citations": self._citations(answer, kept),
            "trace": trace,
        }

    def _generate(self, question: str, kept: list[dict], trace: dict) -> str | None:
        context_lines = []
        for i, chunk in enumerate(kept, start=1):
            context_lines.append(
                f"[{i}] [{chunk['doc_id']} · {chunk['section']}] {chunk['text']}"
            )
        system_text = (
            f"{self._local.config['instruction']} "
            "Answer using ONLY the knowledge base context provided in the "
            "user message. Cite every claim inline in the form "
            "[RB-000 · Section] using the doc id and section shown with each "
            f"context passage. If the context does not contain the answer, "
            f"reply with exactly this text and nothing else: {self.refusal_message}"
        )
        user_text = (
            "Knowledge base context:\n" + "\n\n".join(context_lines)
            + f"\n\nQuestion: {question}"
        )
        response = self._converse().converse(
            modelId=self.model_id,
            system=[{"text": system_text}],
            messages=[{"role": "user", "content": [{"text": user_text}]}],
            inferenceConfig={"maxTokens": self.max_tokens, "temperature": self.temperature},
            guardrailConfig=self.guardrail.converse_config,
        )
        trace["converse"] = {
            "stop_reason": response.get("stopReason"),
            "usage": response.get("usage"),
            "guardrail_trace_present": bool(
                (response.get("trace") or {}).get("guardrail")
            ),
        }
        if response.get("stopReason") == "guardrail_intervened":
            return None
        parts = []
        for block in (response.get("output", {}).get("message", {}).get("content") or []):
            if "text" in block:
                parts.append(block["text"])
        return "".join(parts).strip()

    def _citations(self, answer: str, kept: list[dict]) -> list[dict]:
        cited: list[dict] = []
        seen: set[tuple[str, str]] = set()
        for doc_id, section in _CITATION_RE.findall(answer):
            key = (doc_id, section)
            if key in seen:
                continue
            seen.add(key)
            match = next(
                (c for c in kept if c["doc_id"] == doc_id and c["section"] == section),
                next((c for c in kept if c["doc_id"] == doc_id), None),
            )
            cited.append({
                "doc_id": doc_id,
                "title": match.get("title") if match else None,
                "section": section,
            })
        if not cited:  # model answered without markers: cite what was used
            for chunk in kept:
                key = (chunk["doc_id"], chunk["section"])
                if key not in seen:
                    seen.add(key)
                    cited.append(self._cite(chunk))
        return cited
