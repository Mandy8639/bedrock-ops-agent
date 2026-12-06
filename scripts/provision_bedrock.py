"""Provision the live Amazon Bedrock backend and run the frozen eval on it.

This is the single step between "wired" and "live". It creates, in Mani's
AWS account (region from config/bedrock_config.json):

  1. The Bedrock Guardrail from config/guardrail_config.json (same policy
     as the local guardrail) + a published version.
  2. An S3 bucket holding the exported corpus (scripts/export_corpus.py).
  3. An IAM execution role for the Knowledge Base + an OpenSearch
     Serverless vector collection with encryption/network/data policies.
  4. The Bedrock Knowledge Base (Titan Embeddings v2) + S3 data source,
     then starts ingestion and waits for it to complete.
  5. bedrock/state.json with the resource IDs (git-ignored).
  6. The frozen eval against the live backend (eval/run_eval_bedrock.py).

Idempotent: re-running reuses resources recorded in bedrock/state.json or
found by name. Requires AWS credentials with Bedrock model access enabled
(Titan Embeddings + the configured foundation model). Credentials are
resolved by boto3's standard chain and never printed or stored.

Usage:  .venv/bin/python scripts/provision_bedrock.py [--skip-eval]
Exit:   0 = provisioned (and eval passed, unless --skip-eval)
        2 = blocked (no/invalid credentials) — nothing was created
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.bedrock_client import BackendUnavailable, load_bedrock_config, load_state, make_session, preflight, save_state  # noqa: E402
from app.bedrock_guardrail import build_create_guardrail_params  # noqa: E402
from scripts.export_corpus import export_corpus  # noqa: E402

KB_ROLE_NAME = "AmazonBedrockExecutionRoleForKnowledgeBase_ops"
COLLECTION_NAME = "bedrock-ops-kb"
INDEX_NAME = "bedrock-ops-index"


def _retry(fn, description: str, attempts: int = 10, delay: int = 20):
    from botocore.exceptions import ClientError

    last = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except ClientError as exc:
            last = exc
            print(f"  {description}: attempt {attempt} failed "
                  f"({exc.response.get('Error', {}).get('Code')}); retrying in {delay}s")
            time.sleep(delay)
    raise RuntimeError(f"{description} failed after {attempts} attempts: {last}")


def ensure_guardrail(session, state: dict) -> dict:
    bedrock = session.client("bedrock")
    if state.get("guardrail_id") and state.get("guardrail_version"):
        print(f"guardrail: reusing {state['guardrail_id']} v{state['guardrail_version']}")
        return state
    params = build_create_guardrail_params()
    existing = bedrock.list_guardrails(maxResults=100).get("guardrails", [])
    match = next((g for g in existing if g["name"] == params["name"]), None)
    if match:
        guardrail_id = match["id"]
        print(f"guardrail: found existing {guardrail_id}")
    else:
        created = bedrock.create_guardrail(**params)
        guardrail_id = created["guardrailId"]
        print(f"guardrail: created {guardrail_id}")
    version = bedrock.create_guardrail_version(
        guardrailIdentifier=guardrail_id,
        description="Published from config/guardrail_config.json by scripts/provision_bedrock.py",
    )["version"]
    state["guardrail_id"] = guardrail_id
    state["guardrail_version"] = str(version)
    print(f"guardrail: published version {version}")
    return state


def ensure_bucket(session, state: dict, account: str, config: dict) -> dict:
    s3 = session.client("s3")
    bucket = state.get("s3_bucket") or f"{config['knowledge_base']['s3_bucket_prefix']}-{account}"
    try:
        s3.head_bucket(Bucket=bucket)
        print(f"s3: reusing bucket {bucket}")
    except Exception:
        s3.create_bucket(Bucket=bucket)
        print(f"s3: created bucket {bucket}")
    export_dir = ROOT / "bedrock" / "corpus_export"
    written = export_corpus(export_dir)
    prefix = config["knowledge_base"]["s3_key_prefix"]
    for row in written:
        for suffix in ("", ".metadata.json"):
            path = export_dir / f"{row['key']}{suffix}"
            s3.put_object(Bucket=bucket, Key=f"{prefix}{row['key']}{suffix}",
                          Body=path.read_bytes())
    state["s3_bucket"] = bucket
    print(f"s3: uploaded {len(written)} documents (+ metadata) under {prefix}")
    return state


def ensure_kb_role(session, state: dict, account: str, region: str,
                   bucket: str, embedding_model_id: str) -> str:
    iam = session.client("iam")
    role_name = KB_ROLE_NAME
    try:
        role = iam.get_role(RoleName=role_name)["Role"]
        print(f"iam: reusing role {role_name}")
    except iam.exceptions.NoSuchEntityException:
        trust = {
            "Version": "2012-10-17",
            "Statement": [{
                "Effect": "Allow",
                "Principal": {"Service": "bedrock.amazonaws.com"},
                "Action": "sts:AssumeRole",
                "Condition": {
                    "StringEquals": {"aws:SourceAccount": account},
                    "ArnLike": {"aws:SourceArn": f"arn:aws:bedrock:{region}:{account}:knowledge-base/*"},
                },
            }],
        }
        role = iam.create_role(RoleName=role_name,
                               AssumeRolePolicyDocument=json.dumps(trust),
                               Description="Execution role for the bedrock-ops-agent Knowledge Base")["Role"]
        print(f"iam: created role {role_name}")
    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {"Effect": "Allow", "Action": ["bedrock:InvokeModel"],
             "Resource": [f"arn:aws:bedrock:{region}::foundation-model/{embedding_model_id}"]},
            {"Effect": "Allow", "Action": ["s3:GetObject", "s3:ListBucket"],
             "Resource": [f"arn:aws:s3:::{bucket}", f"arn:aws:s3:::{bucket}/*"]},
        ],
    }
    if state.get("collection_arn"):
        policy["Statement"].append(
            {"Effect": "Allow", "Action": ["aoss:APIAccessAll"],
             "Resource": [state["collection_arn"]]})
    iam.put_role_policy(RoleName=role_name, PolicyName="bedrock-ops-kb-access",
                        PolicyDocument=json.dumps(policy))
    state["kb_role_arn"] = role["Arn"]
    return role["Arn"]


def ensure_collection(session, state: dict, role_arn: str) -> dict:
    aoss = session.client("opensearchserverless")
    existing = aoss.list_collections(
        collectionFilters={"name": COLLECTION_NAME}).get("collectionSummaries", [])
    if existing:
        collection_id = existing[0]["id"]
        print(f"aoss: reusing collection {COLLECTION_NAME}")
    else:
        aoss.create_security_policy(
            name="bedrock-ops-enc", type="encryption",
            policy=json.dumps({"Rules": [{"ResourceType": "collection",
                                          "Resource": [f"collection/{COLLECTION_NAME}"]}],
                               "AWSOwnedKey": True}))
        aoss.create_network_policy(
            name="bedrock-ops-net", type="network",
            policy=json.dumps([{"Rules": [{"ResourceType": "collection",
                                           "Resource": [f"collection/{COLLECTION_NAME}"]}],
                                "AllowFromPublic": True}]))
        created = aoss.create_collection(name=COLLECTION_NAME, type="VECTORSEARCH",
                                         standbyReplicas="DISABLED")
        collection_id = created["createCollectionDetail"]["id"]
        print(f"aoss: created collection {COLLECTION_NAME} ({collection_id})")
    detail = _retry(lambda: aoss.batch_get_collection(ids=[collection_id])["collectionDetails"][0],
                    "describe collection")
    while detail["status"] != "ACTIVE":
        print(f"aoss: collection status {detail['status']}; waiting 20s")
        time.sleep(20)
        detail = aoss.batch_get_collection(ids=[collection_id])["collectionDetails"][0]
    state["collection_arn"] = detail["arn"]
    aoss.create_access_policy(
        name="bedrock-ops-data", type="data",
        policy=json.dumps([{
            "Rules": [
                {"ResourceType": "collection", "Resource": [f"collection/{COLLECTION_NAME}"],
                 "Permission": ["aoss:*"]},
                {"ResourceType": "index", "Resource": [f"index/{COLLECTION_NAME}/*"],
                 "Permission": ["aoss:*"]},
            ],
            "Principal": [role_arn],
        }]))
    print("aoss: collection ACTIVE, data-access policy in place")
    return state


def ensure_knowledge_base(session, state: dict, config: dict, region: str,
                          role_arn: str) -> dict:
    bedrock = session.client("bedrock-agent")
    if state.get("knowledge_base_id"):
        print(f"kb: reusing {state['knowledge_base_id']}")
        return state
    kb_cfg = config["knowledge_base"]
    embedding_arn = f"arn:aws:bedrock:{region}::foundation-model/{kb_cfg['embedding_model_id']}"
    created = _retry(
        lambda: bedrock.create_knowledge_base(
            name=kb_cfg["name"],
            description=kb_cfg["description"],
            roleArn=role_arn,
            knowledgeBaseConfiguration={
                "type": "VECTOR",
                "vectorKnowledgeBaseConfiguration": {
                    "embeddingModelArn": embedding_arn,
                    "embeddingModelConfiguration": {
                        "bedrockEmbeddingModelConfiguration": {
                            "dimensions": 1024,
                            "embeddingDataType": "FLOAT32",
                        }
                    },
                },
            },
            storageConfiguration={
                "type": "OPENSEARCH_SERVERLESS",
                "opensearchServerlessConfiguration": {
                    "collectionArn": state["collection_arn"],
                    "vectorIndexName": INDEX_NAME,
                    "fieldMapping": {
                        "vectorField": "bedrock-kb-vector",
                        "textField": "AMAZON_BEDROCK_TEXT_CHUNK",
                        "metadataField": "AMAZON_BEDROCK_METADATA",
                    },
                },
            },
        ),
        "create knowledge base",
    )
    kb_id = created["knowledgeBase"]["knowledgeBaseId"]
    state["knowledge_base_id"] = kb_id
    print(f"kb: created {kb_id}")
    ds = bedrock.create_data_source(
        knowledgeBaseId=kb_id,
        name="ops-runbooks-s3",
        dataSourceConfiguration={
            "type": "S3",
            "s3Configuration": {
                "bucketArn": f"arn:aws:s3:::{state['s3_bucket']}",
                "inclusionPrefixes": [kb_cfg["s3_key_prefix"]],
            },
        },
        vectorIngestionConfiguration={
            "chunkingConfiguration": {
                "chunkingStrategy": kb_cfg["chunking"]["strategy"],
                "fixedSizeChunkingConfiguration": {
                    "maxTokens": kb_cfg["chunking"]["max_tokens"],
                    "overlapPercentage": kb_cfg["chunking"]["overlap_percentage"],
                },
            }
        },
    )
    state["data_source_id"] = ds["dataSource"]["dataSourceId"]
    print(f"kb: data source {state['data_source_id']}")
    return state


def run_ingestion(session, state: dict) -> dict:
    bedrock = session.client("bedrock-agent")
    job = _retry(
        lambda: bedrock.start_ingestion_job(
            knowledgeBaseId=state["knowledge_base_id"],
            dataSourceId=state["data_source_id"],
            description="Ingest the synthetic network-ops corpus"),
        "start ingestion job",
    )["ingestionJob"]
    job_id = job["ingestionJobId"]
    print(f"kb: ingestion job {job_id} started")
    while True:
        current = bedrock.get_ingestion_job(
            knowledgeBaseId=state["knowledge_base_id"],
            dataSourceId=state["data_source_id"],
            ingestionJobId=job_id)["ingestionJob"]
        status = current["status"]
        print(f"kb: ingestion status {status}")
        if status in ("COMPLETE", "FAILED"):
            break
        time.sleep(20)
    stats = current.get("statistics") or {}
    state["ingestion"] = {
        "job_id": job_id,
        "status": status,
        "documents_indexed": stats.get("numberOfDocumentsIndexed"),
        "documents_scanned": stats.get("numberOfDocumentsScanned"),
        "documents_failed": stats.get("numberOfDocumentsFailed"),
        "chunks_created": None,
        "chunks_note": "Bedrock ingestion statistics do not report a chunk count.",
    }
    if status != "COMPLETE":
        raise RuntimeError(f"Ingestion job {job_id} FAILED: {current.get('failureReasons')}")
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-eval", action="store_true",
                        help="Provision only; do not run the live frozen eval")
    args = parser.parse_args()

    config = load_bedrock_config()
    try:
        report = preflight()
    except BackendUnavailable as exc:
        print(f"BLOCKED: {exc}")
        return 2
    session = make_session()
    sts = session.client("sts")
    account = sts.get_caller_identity()["Account"]
    region = config["aws_region"]
    print(f"provisioning in account ***{account[-4:]} / {region} "
          f"(principal {report['principal_arn']})")

    state = load_state() or {}
    state["region"] = region
    state["foundation_model_id"] = config["agent"]["foundation_model_id"]
    state["embedding_model_id"] = config["knowledge_base"]["embedding_model_id"]

    state = ensure_guardrail(session, state)
    save_state(state)
    state = ensure_bucket(session, state, account, config)
    role_arn = ensure_kb_role(session, state, account, region,
                              state["s3_bucket"], state["embedding_model_id"])
    state = ensure_collection(session, state, role_arn)
    # Re-put the role policy now that the collection ARN exists.
    role_arn = ensure_kb_role(session, state, account, region,
                              state["s3_bucket"], state["embedding_model_id"])
    print("iam: waiting 30s for role/policy propagation")
    time.sleep(30)
    state = ensure_knowledge_base(session, state, config, region, role_arn)
    save_state(state)
    state = run_ingestion(session, state)
    save_state(state)
    print(f"provisioned: KB {state['knowledge_base_id']}, guardrail "
          f"{state['guardrail_id']} v{state['guardrail_version']}")

    if args.skip_eval:
        print("skipping live eval (--skip-eval). Run: python -m eval.run_eval_bedrock")
        return 0
    proc = subprocess.run([sys.executable, "-m", "eval.run_eval_bedrock"], cwd=ROOT)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
