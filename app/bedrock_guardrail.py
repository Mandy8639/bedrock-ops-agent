"""Guardrail on real Amazon Bedrock — the live counterpart of app/guardrails.py.

Two jobs:

1. build_create_guardrail_params() translates the repo's declarative
   policy (config/guardrail_config.json — the same file the local Guardrail
   reads) into CreateGuardrail API parameters, so the AWS guardrail and the
   local guardrail are two deployments of ONE policy, not two policies that
   can drift. scripts/provision_bedrock.py uses it to create the guardrail
   and publish a version.

2. BedrockGuardrail wraps the ApplyGuardrail API and returns findings in
   the local Guardrail's shape, so the agent and eval harness see one
   interface. Two honest differences from the local guardrail:
   - Bedrock has no retrieved-document stage: the agent keeps the local
     prompt-attack scan over retrieved chunks (documented in
     app/bedrock_agent.py) because a RAG corpus is an injection surface.
   - Bedrock's contextual grounding check runs inside Converse via
     guardrailConfig; the agent additionally re-runs the local grounding
     verification on the returned answer (same thresholds) so the frozen
     eval's grounding expectations are checked identically on both
     backends.

PII type mapping (local config name -> Bedrock Guardrails type):
  US_SSN -> US_SOCIAL_SECURITY_NUMBER, CREDIT_CARD -> CREDIT_DEBIT_CARD_NUMBER,
  EMAIL -> EMAIL, PHONE -> PHONE.
"""

import json
from pathlib import Path

from .bedrock_client import BackendUnavailable, load_bedrock_config, load_state, make_session
from .guardrails import load_config as load_local_guardrail_config

_PII_TYPE_MAP = {
    "US_SSN": "US_SOCIAL_SECURITY_NUMBER",
    "CREDIT_CARD": "CREDIT_DEBIT_CARD_NUMBER",
    "EMAIL": "EMAIL",
    "PHONE": "PHONE",
}


def build_create_guardrail_params(local_config: dict | None = None) -> dict:
    """Translate config/guardrail_config.json into CreateGuardrail params."""
    cfg = local_config or load_local_guardrail_config()
    grounding = cfg["contextual_grounding_check"]
    params: dict = {
        "name": cfg["name"].lower().replace(" ", "-"),
        "description": (
            "Bedrock deployment of the bedrock-ops-agent guardrail policy "
            "(config/guardrail_config.json): denied topics, content filters, "
            "word filters, PII entities, prompt-attack filter, contextual "
            "grounding check."
        ),
        "topicPolicyConfig": {
            "topicsConfig": [
                {
                    "name": topic["name"],
                    "definition": topic["definition"],
                    "examples": [],
                    "type": "DENY",
                }
                for topic in cfg["denied_topics"]
            ]
        },
        "contentPolicyConfig": {
            "filtersConfig": [
                {
                    "type": f["type"],
                    "inputStrength": f["input_strength"],
                    "outputStrength": f["output_strength"],
                }
                for f in cfg["content_filters"]
            ]
            + [
                {
                    "type": "PROMPT_ATTACK",
                    "inputStrength": cfg["prompt_attack_filter"]["input_strength"],
                    "outputStrength": "NONE",
                }
            ]
        },
        "wordPolicyConfig": {
            "wordsConfig": [{"text": w} for w in cfg["word_filters"]]
        },
        "sensitiveInformationPolicyConfig": {
            "piiEntitiesConfig": [
                {
                    "type": _PII_TYPE_MAP.get(e["type"], e["type"]),
                    "action": e["action"],
                }
                for e in cfg["pii_entities"]
            ]
        },
        "contextualGroundingPolicyConfig": {
            "filtersConfig": [
                {"type": "GROUNDING", "threshold": grounding["groundedness_threshold"]},
                {"type": "RELEVANCE", "threshold": grounding["relevance_threshold"]},
            ]
        },
        "blockedInputMessaging": cfg["blocked_message"],
        "blockedOutputsMessaging": cfg["blocked_message"],
    }
    return params


def _assessment_blocked(assessments: list[dict], local_config: dict) -> tuple[bool, list[dict]]:
    """Map ApplyGuardrail assessments to (blocked, findings).

    BLOCK semantics mirror the local guardrail: a finding blocks when the
    policy action for it is BLOCK. PII entities configured ANONYMIZE do not
    block; entities configured BLOCK do. Topic/content/word findings block.
    """
    pii_actions = {e["type"]: e["action"] for e in local_config["pii_entities"]}
    bedrock_pii_actions = {
        _PII_TYPE_MAP.get(k, k): v for k, v in pii_actions.items()
    }
    findings: list[dict] = []
    blocked = False
    for assessment in assessments:
        for topic in (assessment.get("topicPolicy") or {}).get("topics", []):
            findings.append({"type": "DENIED_TOPIC", "topic": topic.get("name"),
                             "action": "BLOCK"})
            blocked = True
        for filt in (assessment.get("contentPolicy") or {}).get("filters", []):
            findings.append({"type": "CONTENT_FILTER", "category": filt.get("type"),
                             "action": "BLOCK"})
            blocked = True
        word_policy = assessment.get("wordPolicy") or {}
        for word in word_policy.get("customWords", []):
            findings.append({"type": "WORD_FILTER", "word": word.get("match"),
                             "action": "BLOCK"})
            blocked = True
        for entity in (assessment.get("sensitiveInformationPolicy") or {}).get("piiEntities", []):
            action = bedrock_pii_actions.get(entity.get("type"), "BLOCK")
            findings.append({"type": "PII", "entity": entity.get("type"),
                             "action": action})
            if action == "BLOCK":
                blocked = True
    return blocked, findings


class BedrockGuardrail:
    """ApplyGuardrail wrapper returning local-Guardrail-shaped results."""

    def __init__(self, state: dict | None = None, runtime_client=None,
                 local_config: dict | None = None):
        self.local_config = local_config or load_local_guardrail_config()
        self.config = load_bedrock_config()
        self.state = state if state is not None else load_state()
        if not self.state or not self.state.get("guardrail_id"):
            raise BackendUnavailable(
                "The Bedrock Guardrail has not been provisioned in this "
                "environment (bedrock/state.json is missing or has no "
                "guardrail_id). Run scripts/provision_bedrock.py with AWS "
                "credentials that have Bedrock access."
            )
        self.guardrail_id = self.state["guardrail_id"]
        self.version = str(self.state.get("guardrail_version", "DRAFT"))
        self._client = runtime_client

    def _runtime(self):
        if self._client is None:
            self._client = make_session().client("bedrock-runtime")
        return self._client

    @property
    def converse_config(self) -> dict:
        """guardrailConfig block for Converse calls (input+output stages,
        including Bedrock's contextual grounding check, run by the service)."""
        return {
            "guardrailIdentifier": self.guardrail_id,
            "guardrailVersion": self.version,
            "trace": "enabled",
        }

    def _apply(self, source: str, text: str) -> dict:
        response = self._runtime().apply_guardrail(
            guardrailIdentifier=self.guardrail_id,
            guardrailVersion=self.version,
            source=source,
            content=[{"text": {"text": text}}],
        )
        assessments = response.get("assessments", [])
        blocked, findings = _assessment_blocked(assessments, self.local_config)
        intervened = response.get("action") == "GUARDRAIL_INTERVENED"
        outputs = response.get("outputs") or []
        guarded_text = outputs[0].get("text") if outputs else None
        return {
            "stage": source.lower(),
            "guardrail_version": self.version,
            "backend": "amazon-bedrock",
            "action": "BLOCKED" if blocked else ("GUARDRAIL_INTERVENED" if intervened else "NONE"),
            "findings": findings,
            "guarded_text": guarded_text,
            "raw_action": response.get("action"),
        }

    def check_input(self, text: str) -> dict:
        result = self._apply("INPUT", text)
        result["sanitized_text"] = text  # ApplyGuardrail does not rewrite input text
        return result

    def check_output(self, text: str) -> dict:
        return self._apply("OUTPUT", text)
