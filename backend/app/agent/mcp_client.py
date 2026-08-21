# mcp_client.py
import logging
import os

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

# Singleton instance
_mcp_client: MultiServerMCPClient | None = None
_mcp_tools: list | None = None

async def get_research_mcp_tools():
    """Get or create shared MCP client."""
    global _mcp_client, _mcp_tools

    if _mcp_tools is not None:
        return _mcp_tools

    if _mcp_client is None:
        logger.info("Initializing shared MCP client (stdio)...")
        _mcp_client = MultiServerMCPClient(RESEARCH_MCP_SERVER_CONFIG)

    _mcp_tools = await _mcp_client.get_tools()

    logger.info(
        "Loaded %d tools from research MCP server",
        len(_mcp_tools),
    )

    return _mcp_tools