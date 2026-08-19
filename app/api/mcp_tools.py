import logging
logger = logging.getLogger("api.mcp_tools")

def tools_by_name(tools: list) -> dict:
    return {t.name: t for t in tools}


async def call_create_report(tools_index: dict, *, job_id: str, content: str, is_final: bool) -> dict:
    tool = tools_index.get("create_report")
    if tool is None:
        raise RuntimeError("create_report tool not found on the loaded MCP tools — is the MCP server running?")
    result = await tool.ainvoke({"job_id": job_id, "content": content, "is_final": is_final})
    logger.info("create_report via MCP", extra={"job_id": job_id, "is_final": is_final})
    return result


async def call_save_research(
    tools_index: dict, *, job_id: str, subtask_id: str, source: str, content: str, title: str = ""
) -> dict:
    tool = tools_index.get("save_research")
    if tool is None:
        raise RuntimeError("save_research tool not found on the loaded MCP tools — is the MCP server running?")
    result = await tool.ainvoke(
        {"job_id": job_id, "subtask_id": subtask_id, "source": source, "content": content, "title": title}
    )
    return result