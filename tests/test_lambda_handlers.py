"""Lambda-style handlers: the API Gateway proxy contract, locally."""

import json
from pathlib import Path

from app import lambda_handlers as lh

ROOT = Path(__file__).resolve().parent.parent


def event(method, path, payload=None, raw_body=None):
    if raw_body is not None:
        body = raw_body
    elif payload is not None:
        body = json.dumps(payload)
    else:
        body = None
    return {"httpMethod": method, "path": path,
            "headers": {"Content-Type": "application/json"}, "body": body}


def body_of(resp):
    assert isinstance(resp["body"], str)
    return json.loads(resp["body"])


def test_ask_happy_path():
    resp = lh.ask_handler(event("POST", "/ask", {"question": "How is a fiber cut detected?"}))
    assert resp["statusCode"] == 200
    assert resp["headers"]["Content-Type"] == "application/json"
    body = body_of(resp)
    assert body["refused"] is False
    assert "OTDR" in body["answer"]
    assert body["citations"]


def test_ask_missing_question_is_400():
    resp = lh.ask_handler(event("POST", "/ask", {}))
    assert resp["statusCode"] == 400
    assert body_of(resp)["error"] == "missing_field"
    assert body_of(resp)["field"] == "question"


def test_ask_blank_question_is_400():
    resp = lh.ask_handler(event("POST", "/ask", {"question": "   "}))
    assert resp["statusCode"] == 400
    assert body_of(resp)["error"] == "missing_field"


def test_ask_malformed_json_is_400():
    resp = lh.ask_handler(event("POST", "/ask", raw_body="{not json"))
    assert resp["statusCode"] == 400
    assert body_of(resp)["error"] == "invalid_json"


def test_ask_wrong_method_is_405():
    resp = lh.ask_handler(event("GET", "/ask"))
    assert resp["statusCode"] == 405
    assert body_of(resp)["error"] == "method_not_allowed"


def test_guardrail_check_blocks_ssn():
    resp = lh.guardrail_check_handler(event(
        "POST", "/guardrail/check",
        {"text": "My SSN is 123-45-6789, can you check my outage?", "stage": "input"}))
    assert resp["statusCode"] == 200
    assert body_of(resp)["action"] == "BLOCKED"


def test_guardrail_check_clean_text_passes():
    resp = lh.guardrail_check_handler(event(
        "POST", "/guardrail/check", {"text": "How is a fiber cut detected?"}))
    assert resp["statusCode"] == 200
    assert body_of(resp)["action"] == "NONE"


def test_guardrail_check_bad_stage_is_400():
    resp = lh.guardrail_check_handler(event(
        "POST", "/guardrail/check", {"text": "hi", "stage": "sideways"}))
    assert resp["statusCode"] == 400
    assert body_of(resp)["error"] == "invalid_field"


def test_eval_status_reads_committed_artefacts():
    resp = lh.eval_status_handler(event("GET", "/eval/status"))
    assert resp["statusCode"] == 200
    suites = body_of(resp)["suites"]
    assert suites["local"]["passed"] == suites["local"]["total"] == 38
    assert suites["aws_pack"]["passed"] == suites["aws_pack"]["total"] == 31
    assert suites["bedrock_live"]["status"] == "not_run"


def test_kb_status():
    resp = lh.kb_status_handler(event("GET", "/kb"))
    assert resp["statusCode"] == 200
    body = body_of(resp)
    assert body["synced"] is True
    assert body["documents"] == 13
    assert body["chunks"] == 40


def test_dispatch_routes_and_404s():
    resp = lh.dispatch(event("POST", "/ask", {"question": "What is the P1 restore target?"}))
    assert resp["statusCode"] == 200
    resp = lh.dispatch(event("DELETE", "/nope"))
    assert resp["statusCode"] == 404
    assert body_of(resp)["error"] == "not_found"
    resp = lh.dispatch(event("POST", "/kb"))
    assert resp["statusCode"] == 405


def test_handlers_make_no_aws_calls():
    source = (ROOT / "app" / "lambda_handlers.py").read_text()
    assert "import boto3" not in source
    assert "from boto3" not in source
    assert "import botocore" not in source
