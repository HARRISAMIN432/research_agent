"""
Loads the Research MCP Server's tools as LangChain tools via
langchain-mcp-adapters, so the agent calls the same server that
research_mcp_server/ implements instead of the local agent/tools/* wrappers
and rag/retriever.py direct calls used in Phases 3-4.

WHAT THIS REPLACES (Gap 1 fix — now actually wired, not just scaffolded):
- agent/nodes/knowledge_retriever.py: rag.retriever.retrieve(...) is
  replaced by an MCP `search_documents` tool call, IF tools are passed into
  build_graph(router, checkpointer, tools=...). Falls back to the old direct
  call if tools=None (see that module's docstring) — so this is opt-in
  until the MCP server is a hard requirement.
- agent/nodes/web_researcher.py: still uses agent/tools/web_search.py +
  fetch_page.py + extract_content.py as-is. Those aren't MCP tools in this
  design — only the research-owned data layer is behind MCP, not general
  web access. If you want web tools behind MCP too, add them to
  research_mcp_server/tools/ and register here the same way.
- report_generator.py / evidence_verifier.py could call save_research and
  create_report via MCP for persistence instead of leaving state purely
  in-memory until the API layer persists it — NOT wired yet, left as a
  Phase 7 decision since it changes where persistence responsibility lives.

Call get_research_mcp_tools() once at graph-build time (it's async), then
pass the result into build_graph(..., tools=tools):

    tools = await get_research_mcp_tools()
    graph = build_graph(tools=tools)

Since knowledge_retriever_node became async to call these tools, drive the
compiled graph with .ainvoke()/.astream(), not the sync .invoke() — see
graph.py's build_graph() docstring for the same flag.
"""
import logging

from langchain_mcp_adapters.client import MultiServerMCPClient

logger = logging.getLogger("agent.mcp_client")

RESEARCH_MCP_SERVER_CONFIG = {
    "research": {
        "transport": "stdio",
        "command": "python",
        "args": [
            "-m",
            "app.research_mcp_server.server",
            "--transport",
            "stdio",
        ],
    }
}

async def get_research_mcp_tools():
    """Returns a list of LangChain-compatible tools backed by the Research MCP
    Server. Async because MCP client session setup is async — call this once
    at graph-build time (not per-node-invocation) and pass the resulting
    tools into whichever node needs them."""
    client = MultiServerMCPClient(RESEARCH_MCP_SERVER_CONFIG)
    tools = await client.get_tools()
    logger.info("Loaded %d tools from research MCP server: %s", len(tools), [t.name for t in tools])
    return tools