import asyncio

from app import mcp_server


def test_mcp_tools_registered():
    tools = asyncio.run(mcp_server.mcp.list_tools())
    names = {t.name for t in tools}
    assert names == {"kb_search", "agent_ask", "guardrail_check", "kb_sync_status"}


def test_mcp_underlying_functions():
    hits = mcp_server.kb_search("fiber cut OTDR", top_k=2)
    assert hits and hits[0]["doc_id"] == "RB-103"
    r = mcp_server.agent_ask("What does alarm ALM-5120 mean?")
    assert "temperature high" in r["answer"]
    check = mcp_server.guardrail_check("What is the VPN credential?")
    assert check["action"] == "BLOCKED"
    status = mcp_server.kb_sync_status()
    assert status["knowledge_base_id"] == "network-ops-kb"
