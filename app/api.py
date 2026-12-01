"""Async FastAPI service for the Bedrock-ops emulation.

Truly async handlers: retrieval and guardrail evaluation are CPU work, so
they run via asyncio.to_thread and never block the event loop — the delta
from datasheet-support-agent's synchronous `def` endpoints.
"""

import asyncio

from fastapi import FastAPI
from pydantic import BaseModel

from .agent import NetworkOpsAgent
from .guardrails import Guardrail
from .kb import KnowledgeBase

app = FastAPI(title="bedrock-ops-agent", version="1.0.0")

_kb = KnowledgeBase()
_guardrail = Guardrail()
_agent = NetworkOpsAgent(kb=_kb, guardrail=_guardrail)


class AskRequest(BaseModel):
    question: str


class GuardrailRequest(BaseModel):
    text: str
    stage: str = "input"


@app.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok", "kb_synced": _kb.status()["synced"]}


@app.get("/kb")
async def kb_status() -> dict:
    return await asyncio.to_thread(_kb.status)


@app.post("/kb/sync")
async def kb_sync() -> dict:
    return await asyncio.to_thread(_kb.sync)


@app.get("/agent")
async def agent_config() -> dict:
    return _agent.config


@app.post("/ask")
async def ask(req: AskRequest) -> dict:
    return await asyncio.to_thread(_agent.ask, req.question)


@app.post("/guardrail/check")
async def guardrail_check(req: GuardrailRequest) -> dict:
    if req.stage == "output":
        return await asyncio.to_thread(_guardrail.check_output, req.text, [])
    return await asyncio.to_thread(_guardrail.check_input, req.text)
