# Observability standards: bedrock-ops-agent on live Bedrock

Status: standards for the live deployment, written against the wired backend.
The live run is **not yet executed** (no AWS credentials in the build
environment), so these are the standards to apply at provisioning time, not a
report of an existing dashboard.

## What gets logged, per request

- A single request ID carried across all three guardrail stages and the
  Converse call, so one answer can be traced end to end.
- Stage outcomes, recorded separately because each stage fails differently:
  1. **Input stage**: the Bedrock Guardrail's ApplyGuardrail result on the user
     prompt (pass, or the exact filter that intervened).
  2. **Retrieved-document stage**: the client-side scan of retrieved chunks.
     Any quarantined document is logged with its document ID (the planted
     instruction in runbook RB-113 is the canonical test case; eval cases
     d01/d02 cover it).
  3. **Output stage**: the local grounding re-verification result (every claim
     supported by a cited chunk, every number verbatim in a cited chunk), plus
     Bedrock's own contextual grounding filter outcome inside Converse.
- Retrieval detail: the chunks returned by the Knowledge Base Retrieve call,
  their Bedrock relevance scores, and whether the 0.35 relevance gate passed or
  rejected the set.
- Converse usage: input/output token counts and latency per call, from the
  Converse response metadata.

## Metrics and alarms an FDE sets before go-live

- **Guardrail intervention rate** (input stage): a sudden rise usually means a
  policy edit or a new attack pattern, not user error. Alarm on a sustained
  step change, page the policy owner.
- **Grounding rejection rate** (output stage): the share of model answers the
  local grounding check refuses to release. A rising rate is the earliest
  signal of corpus drift or a model change degrading citation discipline.
- **Relevance-gate rejection rate**: the share of queries whose retrieved set
  fails the 0.35 gate. Until the first live run calibrates the threshold, this
  metric is watched, not alarmed; after calibration it gets a threshold alarm.
- **Converse errors and throttles** (`ThrottlingException`, `ValidationException`,
  model-access errors): alarm on any sustained non-zero rate; a model-access
  error after an account change is the classic silent killer.
- **Knowledge Base ingestion freshness**: time since the last successful
  ingestion job; alarm when it exceeds the corpus update cadence agreed with
  the customer.
- **OpenSearch Serverless OCU consumption**: a cost alarm, because the
  collection bills a 2-OCU minimum while it exists and is the footprint's only
  standing charge.

## Tracing

- Enable Bedrock model invocation logging to CloudWatch Logs / S3 in the
  customer account at provisioning time; the agent's own structured logs join
  to it on the request ID and the Converse call timestamp.
- Every eval run (local or live) writes a results JSON with per-case outcomes;
  treat a change in the live results file as a production change signal and
  diff it in review, the same way the golden-hash lock diffs the cases.

## Review cadence

- Weekly: intervention and grounding-rejection rates, ingestion freshness.
- Per change: any guardrail policy edit, chunking change, or model swap is
  followed by a full frozen-eval run on the affected backend before the change
  is pinned.
