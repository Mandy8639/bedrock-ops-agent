# Engagement runbook: deploying bedrock-ops-agent into a customer AWS account

Status of this runbook: written against the wired live backend (code, configs and
provisioning script all in this repo and covered by offline tests). The live run
itself is **not yet executed**: the build environment holds no AWS credentials, so
no resource has been provisioned and no live score exists. Every step below is
the exact step to execute once credentials are provided; nothing here is written
as if it already happened.

## 1. Prerequisites (customer account)

- An AWS account with Amazon Bedrock enabled in **us-east-1** (the region pinned
  in `config/bedrock_config.json`).
- Bedrock model access granted for:
  - `amazon.titan-embed-text-v2:0` (Knowledge Base embeddings)
  - `amazon.nova-lite-v1:0` (Converse foundation model; any enabled Claude or
    Nova model can be substituted in `config/bedrock_config.json`)
- An IAM principal for the deployment engineer with permissions to create and
  manage: Bedrock Knowledge Bases and Guardrails, S3 buckets and objects, and
  the OpenSearch Serverless collection the Knowledge Base creates, plus
  `bedrock:InvokeModel` / Converse and Retrieve on the resources created.
- Python 3.12 with the repo's `.venv` installed (`requirements.txt`, boto3).

## 2. Provision (one command)

```
.venv/bin/python scripts/provision_bedrock.py
```

The script is idempotent and does, in order:

1. Creates the Bedrock Guardrail from `config/guardrail_config.json` (the same
   declarative policy the local backend enforces: denied topics, content
   filters, word filters, PII actions, prompt-attack filter, contextual
   grounding thresholds) and publishes it as a numbered version.
2. Creates the S3 bucket (`bedrock-ops-agent-kb` prefix) and uploads the corpus
   exported from `app/corpus_data.py` under `corpus/`.
3. Creates the Knowledge Base `network-ops-kb` (Titan Embeddings v2, fixed-size
   512-token chunks with 20% overlap, hybrid search, 5 results) backed by an
   OpenSearch Serverless collection, and starts ingestion.
4. Records every resource ID in `bedrock/state.json` (git-ignored, never
   committed) and runs the live eval (step 3) unless told to skip it.

## 3. Validate

```
.venv/bin/python -m eval.run_eval_bedrock
```

- The runner first verifies the frozen cases against `eval/golden_hashes.json`;
  a hash mismatch aborts the run. The 38 cases are identical to the local eval.
- Results land in `eval/results_bedrock.json`, reported separately from the
  local score, failures included.
- Known calibration caveat: the live relevance-gate threshold (0.35 in
  `config/bedrock_config.json`) is a starting value on Bedrock's own score
  scale, uncalibrated until this first run measures the distribution. Failures
  caused by the gate are reported as measured, never tuned away silently.

## 4. Cost shape at eval scale

- Bedrock usage for 13 small documents and 38 short Converse calls: well under
  one US dollar.
- The OpenSearch Serverless collection is the only standing charge (a minimum
  of 2 OCUs while it exists). Delete it at teardown (step 5) or at the end of
  any evaluation window; nothing else in the footprint bills while idle.

## 5. Teardown

1. Delete the OpenSearch Serverless collection (stops the only standing cost).
2. Delete the Knowledge Base and its data source.
3. Empty and delete the S3 corpus bucket.
4. Delete the Guardrail and its published versions.
5. Confirm `bedrock/state.json` matches the account (no orphaned resources).

## 6. Handover notes for the customer team

- Guardrail policy changes are made in `config/guardrail_config.json`, land in
  DRAFT, and only take effect for the agent when a new version is published and
  pinned in `bedrock/state.json`. Never edit the published version in place.
- Chunking differs between the local backend (section-aware, 120 tokens) and
  the live KB (fixed 512 tokens). Retrieval behaviour therefore differs; the
  frozen eval, not intuition, is the arbiter after any chunking change.
