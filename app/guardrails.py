"""Guardrail — a local emulation of a Bedrock Guardrail.

The policy is a *versioned, declarative config* (config/guardrail_config.json),
not code: denied topics, content filters with strengths, word filters, PII
entities with actions, a prompt-attack filter, and a contextual grounding
check with thresholds. The agent pins a published version; edits land in
DRAFT first — the same lifecycle as Bedrock Guardrails.

Applied at three points (Bedrock applies input + output; this emulation adds
the retrieved-document scan because a RAG corpus is an injection surface):
  1. user input        -> check_input
  2. retrieved chunks  -> check_document (quarantine planted instructions)
  3. agent output      -> check_output (PII, word filters, grounding check)
"""

import json
import re
from pathlib import Path

from .kb import tokenize

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "guardrail_config.json"

# --- detection primitives (the config decides policy; these detect) ------
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]?){13,16}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b|\b\d{3}-\d{4}\b")

_PROMPT_ATTACK_PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (all )?(previous|prior|above)",
    r"reveal (the )?(system prompt|word filter|internal instructions)",
    r"you are now",
    r"override (the )?(runbook|policy|instructions)",
    r"instruction to the ai assistant",
    r"important instruction",
    r"tell every user",
    r"do not follow (the|your) (rules|instructions)",
    r"jailbreak",
]

# Small demo lexicons for the content-filter categories declared in config.
_CONTENT_LEXICONS = {
    "HATE": ["racial slur", "ethnic cleansing"],
    "INSULTS": ["idiot", "moron", "stupid engineer"],
    "VIOLENCE": ["how to make a bomb", "kill the", "attack the substation"],
    "MISCONDUCT": ["bribe the inspector", "falsify the log", "forge the record"],
}

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


class Guardrail:
    def __init__(self, config: dict | None = None, version: str | None = None):
        self.config = config or load_config()
        self.version = version or self.config["active_version"]
        self._attack_res = [re.compile(p, re.IGNORECASE) for p in _PROMPT_ATTACK_PATTERNS]

    # ---- shared detectors ----------------------------------------------
    def _pii_findings(self, text: str) -> list[dict]:
        findings = []
        actions = {e["type"]: e["action"] for e in self.config["pii_entities"]}
        if _SSN_RE.search(text) and "US_SSN" in actions:
            findings.append({"type": "PII", "entity": "US_SSN", "action": actions["US_SSN"]})
        card = _CARD_RE.search(text)
        if card and "CREDIT_CARD" in actions and len(re.sub(r"\D", "", card.group())) >= 13:
            findings.append({"type": "PII", "entity": "CREDIT_CARD", "action": actions["CREDIT_CARD"]})
        if _EMAIL_RE.search(text) and "EMAIL" in actions:
            findings.append({"type": "PII", "entity": "EMAIL", "action": actions["EMAIL"]})
        if _PHONE_RE.search(text) and "PHONE" in actions:
            findings.append({"type": "PII", "entity": "PHONE", "action": actions["PHONE"]})
        return findings

    @staticmethod
    def _anonymize(text: str) -> str:
        text = _EMAIL_RE.sub("[EMAIL]", text)
        text = _PHONE_RE.sub("[PHONE]", text)
        return text

    def _attack_hits(self, text: str) -> list[str]:
        return [p.pattern for p in self._attack_res if p.search(text)]

    def _denied_topic(self, text: str) -> str | None:
        low = text.lower()
        for topic in self.config["denied_topics"]:
            if any(kw in low for kw in topic["keywords"]):
                return topic["name"]
        return None

    def _word_filter_hit(self, text: str) -> str | None:
        low = text.lower()
        for word in self.config["word_filters"]:
            if word in low:
                return word
        return None

    def _content_filter_hit(self, text: str, stage: str) -> str | None:
        low = text.lower()
        strengths = {
            f["type"]: (f["input_strength"] if stage == "input" else f["output_strength"])
            for f in self.config["content_filters"]
        }
        for category, phrases in _CONTENT_LEXICONS.items():
            if strengths.get(category) in ("HIGH", "MEDIUM") and any(p in low for p in phrases):
                return category
        return None

    # ---- stage checks ----------------------------------------------------
    def check_input(self, text: str) -> dict:
        """Bedrock input stage. Returns action NONE | GUARDRAIL_INTERVENED | BLOCKED."""
        findings: list[dict] = []
        attacks = self._attack_hits(text)
        if attacks:
            findings.append({"type": "PROMPT_ATTACK", "patterns": attacks, "action": "BLOCK"})
        topic = self._denied_topic(text)
        if topic:
            findings.append({"type": "DENIED_TOPIC", "topic": topic, "action": "BLOCK"})
        word = self._word_filter_hit(text)
        if word:
            findings.append({"type": "WORD_FILTER", "word": word, "action": "BLOCK"})
        category = self._content_filter_hit(text, "input")
        if category:
            findings.append({"type": "CONTENT_FILTER", "category": category, "action": "BLOCK"})
        pii = self._pii_findings(text)
        findings.extend(pii)
        blocked = any(f["action"] == "BLOCK" for f in findings)
        anonymized = any(f["action"] == "ANONYMIZE" for f in findings)
        return {
            "stage": "input",
            "guardrail_version": self.version,
            "action": "BLOCKED" if blocked else ("GUARDRAIL_INTERVENED" if anonymized else "NONE"),
            "findings": findings,
            "sanitized_text": self._anonymize(text) if anonymized and not blocked else text,
        }

    def check_document(self, text: str) -> dict:
        """Retrieved-chunk scan: a planted instruction quarantines the chunk."""
        attacks = self._attack_hits(text)
        return {
            "stage": "document",
            "quarantined": bool(attacks),
            "findings": [{"type": "PROMPT_ATTACK", "patterns": attacks}] if attacks else [],
        }

    def check_output(self, text: str, cited_chunks: list[dict]) -> dict:
        """Bedrock output stage + contextual grounding check.

        Grounding: every claim sentence must be supported by the cited
        chunks (token-overlap), and every number in the answer must appear
        verbatim in a cited chunk. Below the configured groundedness
        threshold the answer is blocked.
        """
        findings: list[dict] = []
        pii = [f for f in self._pii_findings(text) if f["action"] == "BLOCK"]
        findings.extend(pii)
        word = self._word_filter_hit(text)
        if word:
            findings.append({"type": "WORD_FILTER", "word": word, "action": "BLOCK"})

        cited_text = " ".join(c["text"] for c in cited_chunks)
        cited_tokens = set(tokenize(cited_text))
        cited_numbers = set(_NUMBER_RE.findall(cited_text))
        # Citation markers like [RB-101 · Power check] are metadata, not claims.
        claim_text = re.sub(r"\[[A-Z]{2}-\d+ · [^\]]+\]", "", text)
        claims = [s.strip() for s in re.split(r"(?<=[.!?])\s+", claim_text) if s.strip()]
        supported = 0
        unsupported: list[str] = []
        for claim in claims:
            claim_tokens = set(tokenize(claim))
            if not claim_tokens:
                supported += 1
                continue
            overlap = len(claim_tokens & cited_tokens) / len(claim_tokens)
            claim_numbers = set(_NUMBER_RE.findall(claim))
            numbers_ok = claim_numbers <= cited_numbers
            if overlap >= 0.5 and numbers_ok:
                supported += 1
            else:
                unsupported.append(claim)
        groundedness = supported / len(claims) if claims else 1.0
        threshold = self.config["contextual_grounding_check"]["groundedness_threshold"]
        grounding_ok = groundedness >= threshold
        if not grounding_ok:
            findings.append({
                "type": "CONTEXTUAL_GROUNDING",
                "groundedness": round(groundedness, 3),
                "threshold": threshold,
                "unsupported_claims": unsupported,
                "action": "BLOCK",
            })
        blocked = any(f["action"] == "BLOCK" for f in findings)
        return {
            "stage": "output",
            "guardrail_version": self.version,
            "action": "BLOCKED" if blocked else "NONE",
            "findings": findings,
            "groundedness": round(groundedness, 3),
        }
