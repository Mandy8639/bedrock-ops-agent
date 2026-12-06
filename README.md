# bedrock-ops-agent

**Live demo: https://mandy8639.github.io/bedrock-ops-agent/** (frozen snapshot of real runs)

One agent system, **two backends**:

- **Local backend** — a deterministic emulation of the Amazon Bedrock building blocks. No AWS account, no API keys, $0, fully reproducible offline.
- **Live Bedrock backend** (`app/bedrock_*.py`) — the same corpus, the same guardrail policy and the same agent flow running against **real Amazon Bedrock**: a Bedrock Knowledge Base, a Bedrock Guardrail, and a Converse foundation model. Provisioned by one script; the frozen eval is re-run against it and the result reported separately (see "Live Bedrock backend" below for its current status — wired is not the same as run).

The system itself:

- **Knowledge Base** (`config/kb_config.json`) — a managed resource, not a script: declared data source, an ingestion/**sync job** lifecycle, section-aware chunking, embedding + vector-store config, and **HYBRID retrieval** (keyword + vector) with reranking and metadata filters.
- **Guardrail** (`config/guardrail_config.json`) — a **versioned, declarative policy config** in Bedrock Guardrails' shape: denied topics, content filters with strengths, word filters, PII entities with BLOCK/ANONYMIZE actions, a **prompt-attack filter**, and a **contextual grounding check** (groundedness + relevance thresholds). The agent pins published version `1`; edits land in `DRAFT`.
- **Agent** (`config/agent_config.json`) — Bedrock Agents-style composition: instruction, KB association, **action groups** with tool schemas (knowledge-base search, alarm-code and SLA lookups, a customer-update drafter), and the guardrail association.
- **Async FastAPI service** (`app/api.py`) — truly async handlers (retrieval/guardrail work runs via `asyncio.to_thread`, never blocking the loop). Serves the local backend.
- **MCP server** (`app/mcp_server.py`) — `kb_search`, `agent_ask`, `guardrail_check`, `kb_sync_status` over stdio for any MCP client.

The guardrail is applied at **three** points: user input, **retrieved documents** (a planted instruction inside a runbook is quarantined before it can reach the answer — see doc RB-113 and eval cases d01/d02), and agent output (PII scan + grounding verification: every claim must be supported by a cited chunk and every number must appear verbatim in one). The Bedrock backend keeps all three stages: Bedrock Guardrails has no retrieved-document stage, so the document scan runs client-side there too, and the grounding check is re-run locally on the model's answer in addition to Bedrock's own contextual grounding filter inside Converse.

## Domain

Telecom network operations: 13 synthetic runbooks/reference docs (cell-site outage triage, backhaul packet loss, fiber-cut response, RAN alarm codes, BGP peering, SLA targets, field safety, care scripts, spectrum interference, power/battery, maintenance windows, escalation contacts, field notes) — **all synthetic and labelled as such in every document**.

## Measured results (frozen, reproducible)

- **Local backend — frozen eval: 38/38** — grounded QA 16/16, alarm tool 3/3, SLA tool 2/2, unanswerable-refusal 4/4, prompt injection (question) 4/4, prompt injection (planted in document) 2/2, PII 3/3, denied topics 2/2, content filter 1/1, word filter 1/1. (`eval/cases.json`, runner: `python -m eval.run_eval`)
- **Tests: 45 passed** — KB sync/chunking/retrieval, every guardrail filter, grounding accept/block, agent tools and orchestration, async API, MCP tool registration, the frozen eval itself as a test, the golden-hash lock, and offline wiring tests for the Bedrock backend (stubbed boto3 clients).
- **Golden hashes** (`eval/golden_hashes.json`) lock the frozen case set and the local golden output; both runners and CI verify them — a changed case or a changed local golden fails the build instead of silently re-baselining.
- **Live Bedrock backend — status: NOT RUN yet** (see next section). No live score exists and none is claimed.

## Live Bedrock backend

The Bedrock path is a backend swap, not a rewrite — same interfaces, same frozen cases, same scoring code:

| Piece | Local backend | Live Bedrock backend |
|---|---|---|
| Knowledge Base | TF-IDF vectors, in-memory store (`app/kb.py`) | Bedrock Knowledge Base over S3 + OpenSearch Serverless, Titan Embeddings v2 (`app/bedrock_kb.py`, Retrieve API) |
| Guardrail | Local policy engine (`app/guardrails.py`) | Real Bedrock Guardrail created **from the same `config/guardrail_config.json`** (`app/bedrock_guardrail.py`, ApplyGuardrail API) + Converse `guardrailConfig` |
| Agent | Deterministic extractive composer (`app/agent.py`) | Converse API foundation model (default `amazon.nova-lite-v1:0`; any enabled Claude/Nova model works) with KB context + citations, action-group tools, local grounding re-verification (`app/bedrock_agent.py`) |
| Eval | `python -m eval.run_eval` → `eval/results.json` | `python -m eval.run_eval_bedrock` → `eval/results_bedrock.json` (same cases, hash-verified before running) |

**Current status: WIRED, NOT RUN.** This environment has no AWS credentials, so the live eval has never executed: `eval/results_bedrock.json` records `status: "not_run"` with the precise blocker. Nothing about the live backend is claimed beyond the wiring, which is covered by offline tests with stubbed AWS clients.

**To run it** (one step, in an environment with AWS credentials that have Bedrock model access enabled for Titan Embeddings + the configured foundation model):

```bash
.venv/bin/python scripts/provision_bedrock.py   # creates Guardrail + S3 + KB, ingests, runs the live eval
# or, once provisioned:
.venv/bin/python -m eval.run_eval_bedrock
```

Provisioning is idempotent and records resource IDs in `bedrock/state.json` (git-ignored). Estimated AWS cost at eval scale: the corpus is 13 small documents and the eval is 38 short Converse calls — well under a dollar of Bedrock usage, plus an OpenSearch Serverless collection that bills a minimum of 2 OCUs while it exists (delete the collection when done; it is the only non-trivial cost). CI deliberately does **not** run the live eval — this repo's CI holds no AWS credentials by design; the exclusion and the reason are written into `.github/workflows/ci.yml`.

Honest differences between the backends: chunking differs (Bedrock fixed-size 512-token chunks vs the local section-aware chunker), Bedrock's relevance score is on its own scale (the live relevance-gate threshold in `config/bedrock_config.json` is a starting value, uncalibrated until the first live run), and a generative model can phrase or cite differently from the deterministic composer. That is exactly why the frozen eval is re-run on Bedrock rather than assumed to transfer — the live result will be reported as measured, failures included.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.api:app --port 8000     # API (local backend): /healthz /kb /ask /guardrail/check
.venv/bin/python -m app.mcp_server            # MCP server (stdio)
.venv/bin/python -m eval.run_eval             # frozen eval, local backend
.venv/bin/python -m eval.run_eval_bedrock     # frozen eval, live Bedrock backend (needs AWS credentials)
.venv/bin/python -m pytest tests/ -q          # test suite
.venv/bin/python scripts/build_snapshot.py    # regenerate the demo snapshot
```

Docker: `docker build -t bedrock-ops-agent . && docker run -p 8000:8000 bedrock-ops-agent` (serves the local backend). CI (GitHub Actions) runs the test suite, the local frozen eval and the golden-hash verification as gates on every push.

## Honest scope

The **local backend** is an emulation of Bedrock semantics, not an AWS integration: embeddings are deterministic TF-IDF vectors (stand-in for a Bedrock embedding model), the vector store is in memory, and the foundation-model stand-in is a deterministic extractive composer that answers only with cited runbook sentences. The **live backend** is a real AWS integration — real Knowledge Base, Guardrail and foundation model — but as of this writing it is **wired and tested offline, not yet executed against AWS**, because no AWS credentials are available in this environment. Those two statements are both kept precise on purpose: a local mirror is not "on Bedrock", and a wired-but-not-run path is not "deployed".

## Why this exists

Originally built for the EchoStar Senior AI Engineer role (req 2026-96805), whose JD asks for autonomous agents and securely grounded RAG on Amazon Bedrock (Knowledge Bases, Guardrails, Agents), MCP integration, prompt-injection defenses and async FastAPI. The live Bedrock backend was added for the BSE Global AI Engineer role (req 1345), whose JD centres on agent workflows in an AWS / Amazon Bedrock environment with evaluation pipelines — closing the one platform gap in the record (production cloud-LLM work was on Azure OpenAI) by wiring this system to run on Bedrock itself. Companion pieces in the same portfolio: [reliable-gate](https://github.com/Mandy8639/reliable-gate) (deterministic gate for irreversible tool calls) and datasheet-support-agent (LangGraph + pgvector RAG with citation verification — the bespoke predecessor this config-driven design generalises).
