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
- **AWS Pack** (`app/opensearch_retrieval.py`, `app/lambda_handlers.py`, `app/reranker_training.py`, declared in `config/aws_pack_config.json`) — local implementations **in the shape of** the other AWS AI/ML services: an OpenSearch-shaped hybrid retrieval layer, Lambda-style handlers behind the API Gateway proxy contract, and a SageMaker-shaped training job. See "AWS Pack" below — including what it is *not*.

The guardrail is applied at **three** points: user input, **retrieved documents** (a planted instruction inside a runbook is quarantined before it can reach the answer — see doc RB-113 and eval cases d01/d02), and agent output (PII scan + grounding verification: every claim must be supported by a cited chunk and every number must appear verbatim in one). The Bedrock backend keeps all three stages: Bedrock Guardrails has no retrieved-document stage, so the document scan runs client-side there too, and the grounding check is re-run locally on the model's answer in addition to Bedrock's own contextual grounding filter inside Converse.

## Domain

Telecom network operations: 13 synthetic runbooks/reference docs (cell-site outage triage, backhaul packet loss, fiber-cut response, RAN alarm codes, BGP peering, SLA targets, field safety, care scripts, spectrum interference, power/battery, maintenance windows, escalation contacts, field notes) — **all synthetic and labelled as such in every document**.

## Measured results (frozen, reproducible)

- **Local backend — frozen eval: 38/38** — grounded QA 16/16, alarm tool 3/3, SLA tool 2/2, unanswerable-refusal 4/4, prompt injection (question) 4/4, prompt injection (planted in document) 2/2, PII 3/3, denied topics 2/2, content filter 1/1, word filter 1/1. (`eval/cases.json`, runner: `python -m eval.run_eval`)
- **AWS Pack — frozen eval: 31/31** — hybrid retrieval 7/7, OpenSearch-shaped API 4/4, Lambda handler contract 10/10, training artefact 4/4, grounded pipeline on the OpenSearch-shaped backend 6/6. (`eval/cases_aws_pack.json`, runner: `python -m eval.run_eval_aws_pack`)
- **Tests: 76 passed** — KB sync/chunking/retrieval, every guardrail filter, grounding accept/block, agent tools and orchestration, async API, MCP tool registration, the frozen eval itself as a test, the golden-hash lock, offline wiring tests for the Bedrock backend (stubbed boto3 clients), plus the AWS Pack: retrieval modes and shaped API, handler contract, training-artefact determinism, and the AWS Pack frozen eval + its own golden lock.
- **Golden hashes** (`eval/golden_hashes.json`) lock the frozen case set and the local golden output; both runners and CI verify them — a changed case or a changed local golden fails the build instead of silently re-baselining. The AWS Pack has its own separate lock (`eval/golden_hashes_aws_pack.json`); the original lock is untouched.
- **Retrieval comparison** (`eval/retrieval_comparison.json`, `python scripts/compare_retrieval.py`) — on the 22 frozen corpus questions: existing KB hybrid hit@1 20/22, hit@5 22/22; OpenSearch-shaped hybrid hit@1 20/22, hit@5 22/22; BM25-only hit@1 19/22; kNN-only hit@1 20/22. The grounded pipeline scores identically on either backend (answered 22/22, citations 22/22, mean groundedness 1.0, frozen set 38/38 both ways). The modes diverge on the adversarial queries in the AWS Pack suite, not on the plain frozen questions — both facts are recorded.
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

## AWS Pack — OpenSearch, Lambda, SageMaker in shape, local in fact

The Hitachi Digital Services JD names "AWS AI/ML services (Bedrock, SageMaker, OpenSearch, Lambda)" as a preferred item. Bedrock is covered above (wired, not run). The AWS Pack evidences the other three — as **local implementations in the shape of the services**, measured by their own frozen suite (`eval_aws_pack`, 31 cases). The exact labelling, used consistently in the code, the artefacts and the demo:

> **The AWS Pack components are local implementations in the shape of the AWS services: the retrieval layer mirrors OpenSearch hybrid-search request/response shapes but runs in-process over the same TF-IDF vectors; the handlers mirror the Lambda + API Gateway proxy contract but run locally with no AWS SDK calls; the training artefact declares a SageMaker-shaped job and endpoint config, but the run that produced its metrics executed locally — it was not submitted to SageMaker. No live AWS deployment exists, and the live Bedrock run remains NOT RUN: `scripts/provision_bedrock.py` is still the one-command path if AWS credentials are ever provided.**

- **OpenSearch-shaped retrieval** (`app/opensearch_retrieval.py`) — an index over the KB's chunks with declared OpenSearch-style settings, a `search()` API taking OpenSearch-shaped bodies (`match`, `knn`, `hybrid`, metadata `post_filter`) and returning OpenSearch-shaped responses (`hits.hits[]._id/_score/_source`). Hybrid = Okapi BM25 + kNN cosine over the KB's TF-IDF vectors (the local embedding stand-in), fused by reciprocal rank fusion. A `retrieve()` adapter matches `KnowledgeBase.retrieve` exactly, so the grounded pipeline runs on either backend — and passes the same frozen 38/38 on both (measured, `eval/retrieval_comparison.json`). One deviation, stated in the module: the `knn` clause takes `query_text` instead of a raw vector, because the embeddings here are derived from text. The frozen suite also records where hybrid does **not** win: for a bare alarm-code query ("What does alarm ALM-6200 mean?") the vector mode buries the right chunk at rank 3 and the hybrid only recovers it to rank 2 — rank 1 stays wrong, frozen as a documented limitation (case r03), as is a voltage question every mode misses at rank 1 (case r07).
- **Lambda-style handlers** (`app/lambda_handlers.py`) — the agent's core operations (`POST /ask`, `POST /guardrail/check`, `GET /eval/status`, `GET /kb`) as Lambda-shaped handlers: API Gateway proxy event in, proxy response out, with the standard error mapping (400 invalid JSON / missing field, 405 wrong method, 404 unknown route). They run in-process, import no AWS SDK, and are exercised by tests and eval cases with synthetic proxy events. Module-level singletons mirror Lambda's warm-container reuse.
- **SageMaker-shaped training artefact** (`aws_pack/sagemaker_training_job.json`) — a declarative spec in the shape of a SageMaker `CreateTrainingJob` request plus a `CreateEndpointConfig`, for a logistic-regression reranker over retrieval features. `scripts/run_training_local.py` executed **the same job locally** (same channels, hyperparameters and chunk-level split rule) and recorded the measured result in `aws_pack/training_metrics.json`: on 24 held-out validation pseudo-queries the reranker scores hit@1 0.7917 / MRR 0.8889 against the hybrid baseline's 0.6667 / 0.7600. The spec's own fields make the local execution unmissable — `InstanceType: "local.cpu"`, a `local://` RoleArn, `local://` data URIs, and an `_execution.executed_on_sagemaker: false` block. Caveat kept in the artefact: the training queries are pseudo-queries generated from the corpus itself, so the metrics measure this local pipeline, not real user traffic.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.api:app --port 8000     # API (local backend): /healthz /kb /ask /guardrail/check
.venv/bin/python -m app.mcp_server            # MCP server (stdio)
.venv/bin/python -m eval.run_eval             # frozen eval, local backend
.venv/bin/python -m eval.run_eval_aws_pack    # frozen eval, AWS Pack suite
.venv/bin/python scripts/compare_retrieval.py # KB vs OpenSearch-shaped retrieval comparison
.venv/bin/python scripts/run_training_local.py # local run of the SageMaker-shaped job
.venv/bin/python -m eval.run_eval_bedrock     # frozen eval, live Bedrock backend (needs AWS credentials)
.venv/bin/python -m pytest tests/ -q          # test suite
.venv/bin/python scripts/build_snapshot.py    # regenerate the demo snapshot
```

Docker: `docker build -t bedrock-ops-agent . && docker run -p 8000:8000 bedrock-ops-agent` (serves the local backend). CI (GitHub Actions) runs the test suite, both frozen evals, both golden-hash verifications, and a determinism check on the comparison + training artefacts as gates on every push.

## Honest scope

The **local backend** is an emulation of Bedrock semantics, not an AWS integration: embeddings are deterministic TF-IDF vectors (stand-in for a Bedrock embedding model), the vector store is in memory, and the foundation-model stand-in is a deterministic extractive composer that answers only with cited runbook sentences. The **live backend** is a real AWS integration — real Knowledge Base, Guardrail and foundation model — but as of this writing it is **wired and tested offline, not yet executed against AWS**, because no AWS credentials are available in this environment. The **AWS Pack** is a third, distinct thing: local implementations in the *shape* of OpenSearch, Lambda and SageMaker — real behaviour against the real corpus, with no AWS deployment of any kind behind it. Those three statements are all kept precise on purpose: a local mirror is not "on Bedrock", a wired-but-not-run path is not "deployed", and a service-shaped local implementation is not the service.

## Why this exists

Originally built for the EchoStar Senior AI Engineer role (req 2026-96805), whose JD asks for autonomous agents and securely grounded RAG on Amazon Bedrock (Knowledge Bases, Guardrails, Agents), MCP integration, prompt-injection defenses and async FastAPI. The live Bedrock backend was added for the BSE Global AI Engineer role (req 1345), whose JD centres on agent workflows in an AWS / Amazon Bedrock environment with evaluation pipelines — closing the one platform gap in the record (production cloud-LLM work was on Azure OpenAI) by wiring this system to run on Bedrock itself. The AWS Pack was added for the Hitachi Digital Services AI Engineer role (req R0154453), whose JD's one pattern-level item is the preferred "AWS AI/ML services (Bedrock, SageMaker, OpenSearch, Lambda)": Bedrock was already wired, so the pack evidences the remaining three services in honestly-labelled local form rather than claiming cloud experience that does not exist. Companion pieces in the same portfolio: [reliable-gate](https://github.com/Mandy8639/reliable-gate) (deterministic gate for irreversible tool calls) and datasheet-support-agent (LangGraph + pgvector RAG with citation verification — the bespoke predecessor this config-driven design generalises).
