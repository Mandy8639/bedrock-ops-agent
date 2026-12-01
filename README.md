# bedrock-ops-agent

**Live demo: https://mandy8639.github.io/bedrock-ops-agent/** (frozen snapshot of real runs — the full system runs locally)

A production-style agent system that mirrors **Amazon Bedrock** building blocks locally — no AWS account, no API keys, $0:

- **Knowledge Base** (`config/kb_config.json`) — a managed resource, not a script: declared data source, an ingestion/**sync job** lifecycle, section-aware chunking, embedding + vector-store config, and **HYBRID retrieval** (keyword + vector) with reranking and metadata filters.
- **Guardrail** (`config/guardrail_config.json`) — a **versioned, declarative policy config** in Bedrock Guardrails' shape: denied topics, content filters with strengths, word filters, PII entities with BLOCK/ANONYMIZE actions, a **prompt-attack filter**, and a **contextual grounding check** (groundedness + relevance thresholds). The agent pins published version `1`; edits land in `DRAFT`.
- **Agent** (`config/agent_config.json`) — Bedrock Agents-style composition: instruction, KB association, **action groups** with tool schemas (knowledge-base search, alarm-code and SLA lookups, a customer-update drafter), and the guardrail association.
- **Async FastAPI service** (`app/api.py`) — truly async handlers (retrieval/guardrail work runs via `asyncio.to_thread`, never blocking the loop).
- **MCP server** (`app/mcp_server.py`) — `kb_search`, `agent_ask`, `guardrail_check`, `kb_sync_status` over stdio for any MCP client.

The guardrail is applied at **three** points: user input, **retrieved documents** (a planted instruction inside a runbook is quarantined before it can reach the answer — see doc RB-113 and eval cases d01/d02), and agent output (PII scan + grounding verification: every claim must be supported by a cited chunk and every number must appear verbatim in one).

## Domain

Telecom network operations: 13 synthetic runbooks/reference docs (cell-site outage triage, backhaul packet loss, fiber-cut response, RAN alarm codes, BGP peering, SLA targets, field safety, care scripts, spectrum interference, power/battery, maintenance windows, escalation contacts, field notes) — **all synthetic and labelled as such in every document**.

## Measured results (frozen, reproducible)

- **Frozen eval: 38/38** — grounded QA 16/16, alarm tool 3/3, SLA tool 2/2, unanswerable-refusal 4/4, prompt injection (question) 4/4, prompt injection (planted in document) 2/2, PII 3/3, denied topics 2/2, content filter 1/1, word filter 1/1. (`eval/cases.json`, runner: `python -m eval.run_eval`)
- **Tests: 36 passed** — KB sync/chunking/retrieval, every guardrail filter, grounding accept/block, agent tools and orchestration, async API, MCP tool registration, and the frozen eval itself as a test.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.api:app --port 8000     # API: /healthz /kb /ask /guardrail/check
.venv/bin/python -m app.mcp_server            # MCP server (stdio)
.venv/bin/python -m eval.run_eval             # frozen eval
.venv/bin/python -m pytest tests/ -q          # test suite
.venv/bin/python scripts/build_snapshot.py    # regenerate the demo snapshot
```

## Honest scope

This is a **local emulation of Bedrock semantics, not an AWS integration** — there is no Bedrock code or boto3 anywhere in the repo. Embeddings are deterministic TF-IDF vectors (stand-in for a Bedrock embedding model), the vector store is in memory, and the foundation-model stand-in is a deterministic extractive composer that answers only with cited runbook sentences. That is deliberate: the platform shape (config-driven KB + Guardrails + Agent composition, version pinning, grounding thresholds) is the part worth demonstrating, and it stays fully testable offline. Docker: `docker build -t bedrock-ops-agent . Swapping the composer for a Bedrock foundation modelSwapping the composer for a Bedrock foundation model docker run -p 8000:8000 bedrock-ops-agent`. CI (GitHub Actions) runs the test suite and the frozen eval as a gate on every push. Swapping the composer for a Bedrock foundation model and the TF-IDF store for a real Bedrock Knowledge Base changes the backends, not the architecture.

## Why this exists

Built for the EchoStar Senior AI Engineer role (req 2026-96805), whose JD asks for autonomous agents and securely grounded RAG on Amazon Bedrock (Knowledge Bases, Guardrails, Agents), MCP integration, prompt-injection defenses and async FastAPI. Companion pieces in the same portfolio: [reliable-gate](https://github.com/Mandy8639/reliable-gate) (deterministic gate for irreversible tool calls) and datasheet-support-agent (LangGraph + pgvector RAG with citation verification — the bespoke predecessor this config-driven design generalises).
