# mcp_client.py
import logging
import os

from langchain_mcp_adapters.client import MultiServerMCPClient

logger = logging.getLogger("agent.mcp_client")

RESEARCH_MCP_SERVER_CONFIG = {
    "research": {
        "transport": "streamable_http",
        "url": os.environ["MCP_SERVER_URL"],  # e.g. https://your-render-service.onrender.com/mcp
        "headers": {"Authorization": f"Bearer {os.environ['MCP_SERVER_API_KEY']}"},
    }
}

# Singleton instance
_mcp_client: MultiServerMCPClient | None = None
_mcp_tools: list | None = None

async def get_research_mcp_tools():
    """Get or create shared MCP client (singleton pattern)."""
    global _mcp_client, _mcp_tools
    
    if _mcp_tools is not None:
        return _mcp_tools
    
    if _mcp_client is None:
        logger.info("Initializing shared MCP client (streamable-http)...")
        _mcp_client = MultiServerMCPClient(RESEARCH_MCP_SERVER_CONFIG)
    
    _mcp_tools = await _mcp_client.get_tools()
    logger.info("Loaded %d tools from research MCP server (shared instance)", len(_mcp_tools))
    return _mcp_tools