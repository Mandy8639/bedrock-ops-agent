"""Lambda-style handlers — the agent's core operations packaged as
AWS Lambda handlers behind the API Gateway proxy-integration contract.

Each handler takes an API Gateway proxy event ({"httpMethod", "path",
"headers", "body", ...}) and returns a proxy response ({"statusCode",
"headers", "body"} with a JSON string body). Error mapping follows the
usual API Gateway conventions: 400 for a malformed JSON body or a missing
required field, 405 for the wrong method on a known route, 500 for an
unexpected failure (with the exception class, never a stack trace).

What this is NOT: these functions run in-process, locally. They import no
AWS SDK (no boto3), open no sockets and are not deployed to Lambda. The
claim is the *contract* — the same event/response shapes a real Lambda +
API Gateway deployment would use — exercised by tests with synthetic
proxy events. Module-level singletons mirror Lambda's warm-container
reuse: the KB sync happens once per process, not once per invocation.
"""

import json
from pathlib import Path

from .agent import NetworkOpsAgent
from .guardrails import Guardrail
from .kb import KnowledgeBase

ROOT = Path(__file__).resolve().parent.parent

_agent: NetworkOpsAgent | None = None
_guardrail: Guardrail | None = None
_kb: KnowledgeBase | None = None


def _warm() -> tuple[NetworkOpsAgent, Guardrail, KnowledgeBase]:
    """Warm-container singletons (built once, reused across invocations)."""
    global _agent, _guardrail, _kb
    if _agent is None:
        _kb = KnowledgeBase()
        _guardrail = Guardrail()
        _agent = NetworkOpsAgent(kb=_kb, guardrail=_guardrail)
    return _agent, _guardrail, _kb


def _response(status: int, payload: dict) -> dict:
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(payload),
    }


def _error(status: int, code: str, message: str, **extra) -> dict:
    return _response(status, {"error": code, "message": message, **extra})


def _method_guard(event: dict, expected: str) -> dict | None:
    method = (event or {}).get("httpMethod", "")
    if method != expected:
        return _error(405, "method_not_allowed",
                      f"this route expects {expected}, got {method or 'none'}",
                      expected=expected)
    return None


def _json_body(event: dict) -> tuple[dict | None, dict | None]:
    """Parse the proxy event body. Returns (payload, error_response)."""
    raw = (event or {}).get("body")
    if raw is None or raw == "":
        return {}, None
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None, _error(400, "invalid_json", "request body is not valid JSON")
    if not isinstance(payload, dict):
        return None, _error(400, "invalid_json", "request body must be a JSON object")
    return payload, None


def _require(payload: dict, field: str) -> dict | None:
    value = payload.get(field)
    if value is None or (isinstance(value, str) and not value.strip()):
        return _error(400, "missing_field", f"required field {field!r} is missing or empty",
                      field=field)
    return None


# ---- handlers -------------------------------------------------------------

def ask_handler(event: dict, context: dict | None = None) -> dict:
    """POST /ask — body {"question": str} -> the agent's grounded answer."""
    if (err := _method_guard(event, "POST")) is not None:
        return err
    payload, err = _json_body(event)
    if err is not None:
        return err
    if (err := _require(payload, "question")) is not None:
        return err
    agent, _, _ = _warm()
    try:
        return _response(200, agent.ask(payload["question"]))
    except Exception as exc:  # proxy contract: map, never leak a stack trace
        return _error(500, "internal_error", f"{type(exc).__name__}: {exc}")


def guardrail_check_handler(event: dict, context: dict | None = None) -> dict:
    """POST /guardrail/check — body {"text": str, "stage": "input"|"output"}."""
    if (err := _method_guard(event, "POST")) is not None:
        return err
    payload, err = _json_body(event)
    if err is not None:
        return err
    if (err := _require(payload, "text")) is not None:
        return err
    stage = payload.get("stage", "input")
    if stage not in ("input", "output"):
        return _error(400, "invalid_field", "stage must be 'input' or 'output'",
                      field="stage")
    _, guardrail, _ = _warm()
    try:
        if stage == "output":
            result = guardrail.check_output(payload["text"], [])
        else:
            result = guardrail.check_input(payload["text"])
        return _response(200, result)
    except Exception as exc:
        return _error(500, "internal_error", f"{type(exc).__name__}: {exc}")


def eval_status_handler(event: dict, context: dict | None = None) -> dict:
    """GET /eval/status — the committed eval artefacts, read as-is.

    Reports each suite's recorded result; it does not re-run anything.
    A suite whose results file does not exist yet is reported as such.
    """
    if (err := _method_guard(event, "GET")) is not None:
        return err
    suites: dict[str, dict] = {}
    for name, filename in (("local", "results.json"),
                           ("aws_pack", "results_aws_pack.json"),
                           ("bedrock_live", "results_bedrock.json")):
        path = ROOT / "eval" / filename
        if not path.exists():
            suites[name] = {"status": "not_generated"}
            continue
        data = json.loads(path.read_text())
        if name == "bedrock_live":
            suites[name] = {
                "status": data.get("status", "unknown"),
                "passed": data.get("passed"),
                "total": data.get("total"),
                "note": "live Bedrock backend — see eval/results_bedrock.json; "
                        "a status of not_run means wired but never executed",
            }
        else:
            suites[name] = {
                "status": "recorded",
                "passed": data.get("passed"),
                "total": data.get("total"),
                "by_category": data.get("by_category"),
            }
    return _response(200, {"suites": suites})


def kb_status_handler(event: dict, context: dict | None = None) -> dict:
    """GET /kb — knowledge-base sync status (the local KB emulation)."""
    if (err := _method_guard(event, "GET")) is not None:
        return err
    _, _, kb = _warm()
    return _response(200, kb.status())


ROUTES = {
    ("POST", "/ask"): ask_handler,
    ("POST", "/guardrail/check"): guardrail_check_handler,
    ("GET", "/eval/status"): eval_status_handler,
    ("GET", "/kb"): kb_status_handler,
}

_PATH_METHODS = {path: method for (method, path) in ROUTES}


def dispatch(event: dict, context: dict | None = None) -> dict:
    """Route a proxy event by (method, path); 404 for unknown routes,
    405 for a known path with the wrong method."""
    method = (event or {}).get("httpMethod", "")
    path = (event or {}).get("path", "")
    handler = ROUTES.get((method, path))
    if handler is not None:
        return handler(event, context)
    if path in _PATH_METHODS:
        return _error(405, "method_not_allowed",
                      f"this route expects {_PATH_METHODS[path]}, got {method or 'none'}",
                      expected=_PATH_METHODS[path])
    return _error(404, "not_found", f"no route for {method} {path}")
