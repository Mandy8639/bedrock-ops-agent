"""Shared AWS plumbing for the live Bedrock backend.

One place decides whether AWS is reachable at all. Every Bedrock module
imports from here, so the "no credentials" outcome is a single, precise
error — BackendUnavailable — instead of a stack of boto3 stack traces.

Credentials are resolved by boto3's standard chain (environment variables,
shared config/credentials files, IAM role). This repo never reads, prints,
stores or hard-codes credential material.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BEDROCK_CONFIG_PATH = ROOT / "config" / "bedrock_config.json"
STATE_PATH = ROOT / "bedrock" / "state.json"


class BackendUnavailable(RuntimeError):
    """The live Bedrock backend cannot be used right now.

    Raised with a precise, human-actionable reason (no credentials, not
    provisioned, model access missing). Callers must surface the reason
    verbatim and must NOT fall back to claiming a live result.
    """


def load_bedrock_config() -> dict:
    return json.loads(BEDROCK_CONFIG_PATH.read_text())


def load_state() -> dict | None:
    """Provisioning state (resource IDs) written by scripts/provision_bedrock.py."""
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return None


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, sort_keys=True))


def make_session():
    """Build a boto3 session for the configured region, or raise
    BackendUnavailable with the exact blocker."""
    try:
        import boto3
        from botocore.exceptions import BotoCoreError, PartialCredentialsError
    except ImportError as exc:  # pragma: no cover - environment issue
        raise BackendUnavailable(
            "boto3 is not installed in this environment. Install the AWS "
            "dependencies with: pip install -r requirements.txt"
        ) from exc
    config = load_bedrock_config()
    session = boto3.session.Session(region_name=config["aws_region"])
    try:
        credentials = session.get_credentials()
    except PartialCredentialsError as exc:
        raise BackendUnavailable(
            "Partial AWS credentials found (one of access key / secret key "
            "is missing). Provide a complete credential set through the "
            "standard boto3 chain."
        ) from exc
    except BotoCoreError as exc:
        # e.g. the instance-metadata credential probe failing in a
        # sandboxed/proxied environment — still just "no usable
        # credentials here", reported precisely instead of a stack trace.
        raise BackendUnavailable(
            "AWS credential resolution failed "
            f"({type(exc).__name__}: {exc}). No usable credentials are "
            "available in this environment; provide credentials with "
            "Bedrock model access through the Secure Vault flow."
        ) from exc
    if credentials is None:
        raise BackendUnavailable(
            "No AWS credentials are available to boto3 (checked environment "
            "variables, ~/.aws/credentials, ~/.aws/config and instance/task "
            "roles). To run the live Bedrock path, provide AWS credentials "
            "with Amazon Bedrock model access enabled (Titan Embeddings + "
            "the configured foundation model) — credentials go through the "
            "Secure Vault flow, never into this repo or chat."
        )
    return session


def preflight() -> dict:
    """Verify credentials actually work (STS GetCallerIdentity).

    Returns a small report dict. Raises BackendUnavailable on any failure.
    The account ID is masked — it is an identifier, not needed in reports.
    """
    from botocore.exceptions import BotoCoreError, ClientError, EndpointConnectionError

    session = make_session()
    sts = session.client("sts")
    try:
        identity = sts.get_caller_identity()
    except EndpointConnectionError as exc:
        raise BackendUnavailable(
            "AWS credentials exist but STS could not be reached (network or "
            "endpoint error). Check connectivity and retry."
        ) from exc
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "unknown")
        raise BackendUnavailable(
            f"AWS credentials were rejected by STS (error {code}). Provide "
            "valid credentials with Bedrock access."
        ) from exc
    except BotoCoreError as exc:
        raise BackendUnavailable(
            f"STS identity check failed ({type(exc).__name__}: {exc}). "
            "Provide valid credentials with Bedrock access."
        ) from exc
    account = identity.get("Account", "")
    return {
        "ok": True,
        "region": load_bedrock_config()["aws_region"],
        "account": f"***{account[-4:]}" if len(account) >= 4 else "***",
        "principal_arn": identity.get("Arn", "").split("/")[-1],
    }
