# Incident playbook: bedrock-ops-agent on live Bedrock

Status: written against the wired backend and its frozen eval. The live run is
**not yet executed** (no AWS credentials in the build environment); detection
steps that need the live account are written as the actions to take when the
symptom appears in production.

## 1. Answers suddenly blocked for legitimate operations questions

- **Likely cause**: a guardrail policy edit published a stricter version, or
  the contextual grounding thresholds reject answers the corpus supports.
- **Detect**: input-stage intervention rate steps up (see the observability
  standards); affected request IDs show the same filter intervening.
- **Respond**: pin the agent back to the previous published Guardrail version
  recorded in `bedrock/state.json`; re-run the frozen eval on the live backend;
  only re-pin the new version after the eval passes with the policy change
  explained in the change note.
- **Never**: loosen the grounding check or disable a filter to make the
  symptom disappear. The eval exists precisely to arbitrate this.

## 2. An answer contains an instruction that came from a retrieved document

- **Likely cause**: the retrieved-document scan was bypassed or a poisoned
  document entered the corpus. The planted instruction in runbook RB-113 is
  the standing test of this path (eval cases d01/d02).
- **Detect**: output-stage grounding log shows a claim whose only support is
  the quarantined chunk, or a user report quotes runbook text as an
  instruction.
- **Respond**: quarantine the document in the corpus source, re-ingest, verify
  the scan log shows the quarantine event, and re-run cases d01/d02 on the
  live backend before closing the incident.

## 3. Retrieval returns nothing useful (relevance-gate rejections spike)

- **Likely cause**: ingestion failed or is stale, the corpus bucket changed,
  or the 0.35 relevance threshold is miscalibrated for the live score scale.
- **Detect**: relevance-gate rejection rate climbs; ingestion freshness alarm
  fires; Retrieve calls return empty or low-score sets.
- **Respond**: check the last ingestion job status first, then the S3 corpus
  prefix, then, only with live score distributions in hand, recalibrate the
  threshold in `config/bedrock_config.json` and record the change and its
  measured basis. A threshold change without a distribution measurement is
  guessing and is not done.

## 4. Converse calls throttle or fail with model-access errors

- **Likely cause**: account limits, or Bedrock model access for the configured
  foundation model was never granted or was revoked in the account.
- **Detect**: Converse error metric (observability standards); the eval runner
  fails fast with the AWS error surfaced.
- **Respond**: confirm model access in the Bedrock console for the configured
  model (`amazon.nova-lite-v1:0` by default); if limits are the cause, request
  a quota increase rather than retrying harder; a substitute enabled model can
  be set in `config/bedrock_config.json`, followed by a full live eval run,
  because a model swap is a behaviour change.

## 5. Unexpected AWS cost growth

- **Likely cause**: the OpenSearch Serverless collection outlived its
  evaluation window (it bills a 2-OCU minimum while it exists), or invocation
  volume grew beyond eval scale.
- **Detect**: the OCU cost alarm; Cost Explorer grouped by Bedrock and
  OpenSearch Serverless.
- **Respond**: if the deployment is not in active use, run the teardown in the
  engagement runbook (collection first). If it is in use, the collection cost
  is the known standing floor and the variance is in invocation volume;
  investigate the request logs before touching the footprint.

## 6. The frozen eval fails after an AWS-side change

- **Likely cause**: a Bedrock service behaviour change, a model version
  change, or corpus/chunking drift.
- **Detect**: `eval/results_bedrock.json` changes against the previous run;
  the golden-hash lock confirms the cases themselves did not move.
- **Respond**: treat the failing cases as the incident scope. Read each
  failure against its stage logs (input, document, output). Fix the layer
  that actually failed; never edit the frozen cases or labels to restore a
  green run. A case that is genuinely wrong is reported as wrong, with the
  evidence, and changed only through the repo's label-change process.
