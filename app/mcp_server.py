"""MCP server exposing the agent's surface to MCP clients.

Tools mirror the agent's action groups plus the guardrail, so an MCP
client (Claude, an IDE, another agent) gets the same guarded behaviour as
the HTTP API: kb_search, agent_ask, guardrail_check, kb_sync_status.
Run:  python -m app.mcp_server   (stdio transport)
"""

from mcp.server.fastmcp import FastMCP

from .agent import NetworkOpsAgent
from .guardrails import Guardrail
from .kb import KnowledgeBase

mcp = FastMCP("bedrock-ops-agent")

_kb = KnowledgeBase()
_guardrail = Guardrail()
_agent = NetworkOpsAgent(kb=_kb, guardrail=_guardrail)


@mcp.tool()
def kb_search(query: str, top_k: int = 5) -> list[dict]:
    """Hybrid keyword+vector search over the network-ops knowledge base."""
    return _kb.retrieve(query, top_k=top_k)


@mcp.tool()
def agent_ask(question: str) -> dict:
    """Ask the guarded network-ops agent. Answers are grounded and cited,
    or refused when the knowledge base does not cover the question."""
    return _agent.ask(question)


@mcp.tool()
def guardrail_check(text: str) -> dict:
    """Run the input stage of the versioned guardrail policy on text."""
    return _guardrail.check_input(text)


@mcp.tool()
def kb_sync_status() -> dict:
    """Knowledge base sync status and last ingestion job."""
    return _kb.status()


if __name__ == "__main__":
    mcp.run()
