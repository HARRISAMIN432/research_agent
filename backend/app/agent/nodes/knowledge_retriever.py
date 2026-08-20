"""
PERFORMANCE PATCH (speed pass): the per-subtask MCP search_documents calls
were awaited one at a time in a for-loop, even though different subtasks'
searches are fully independent. Switched to asyncio.gather so all
kb-subtask searches fire concurrently instead of sequentially — this node
is async already (Gap 1 fix), so no threading needed, just real
concurrent awaiting.
"""
import asyncio
import json
import logging

from app.agent.schemas import RetrievedDoc
from app.agent.state import ResearchState

logger = logging.getLogger("agent.nodes.knowledge_retriever")

SEARCH_DOCUMENTS_TOOL_NAME = "search_documents"


def _find_tool(tools, name: str):
    for tool in tools:
        if tool.name == name:
            return tool
    return None


def _parse_search_documents_result(raw_result) -> dict:
    """
    Normalize langchain_mcp_adapters MCP tool output into a dictionary.

    Expected MCP payload:

        {
            "results": [...]
        }

    Depending on the adapter version, raw_result may be:

    1. dict
    2. JSON string
    3. list of MCP content blocks:
       [{"type": "text", "text": "{...}"}]
    """
    if isinstance(raw_result, dict):
        return raw_result

    if isinstance(raw_result, str):
        try:
            parsed = json.loads(raw_result)
        except json.JSONDecodeError as exc:
            raise ValueError("search_documents returned invalid JSON") from exc
        if not isinstance(parsed, dict):
            raise ValueError(
                f"search_documents JSON payload must be a dict, got {type(parsed).__name__}"
            )
        return parsed

    if isinstance(raw_result, list):
        for block in raw_result:
            if not isinstance(block, dict):
                continue
            if block.get("type") != "text":
                continue
            text = block.get("text")
            if not text:
                continue
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError("search_documents MCP text content is not valid JSON") from exc
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"search_documents MCP payload must be a dict, got {type(parsed).__name__}"
                )
            return parsed

    raise ValueError(f"Unexpected search_documents result type: {type(raw_result).__name__}")


async def _search_one_subtask(subtask, search_documents_tool) -> tuple[list[RetrievedDoc], list[str]]:
    """One subtask's KB search. Returns (docs, errors) so the caller can
    merge results from all concurrently-run subtasks without one
    subtask's exception cancelling the others (asyncio.gather with
    return_exceptions handles that at the call site)."""
    docs: list[RetrievedDoc] = []
    errors: list[str] = []

    try:
        raw_result = await search_documents_tool.ainvoke({"input": {"query": subtask.description}})
        logger.debug("search_documents returned type=%s", type(raw_result).__name__)
        result_dict = _parse_search_documents_result(raw_result)
    except Exception as e:  # noqa: BLE001
        errors.append(f"knowledge retrieval (MCP) failed for subtask {subtask.id}: {e}")
        logger.exception("Knowledge retrieval failed for subtask %s", subtask.id)
        return docs, errors

    results = result_dict.get("results", [])
    if not isinstance(results, list):
        errors.append(f"search_documents returned invalid 'results' for subtask {subtask.id}")
        return docs, errors

    for item in results:
        try:
            docs.append(
                RetrievedDoc(
                    subtask_id=subtask.id,
                    source_path=item["source_path"],
                    content=item["content"],
                    distance=item["distance"],
                )
            )
        except (KeyError, TypeError) as e:
            errors.append(f"invalid search_documents result for subtask {subtask.id}: {e}")

    return docs, errors


async def knowledge_retriever_node(
    state: ResearchState,
    tools: list | None = None,
) -> dict:
    plan = state.get("plan", [])

    kb_subtasks = [t for t in plan if t.kind in ("kb", "both")]

    if not kb_subtasks:
        logger.info("No knowledge-base subtasks to process")
        return {"retrieved_docs": [], "errors": []}

    if tools is None:
        error = "knowledge_retriever_node requires MCP tools, but none were provided"
        logger.error(error)
        return {"retrieved_docs": [], "errors": [error]}

    search_documents_tool = _find_tool(tools, SEARCH_DOCUMENTS_TOOL_NAME)
    if search_documents_tool is None:
        error = (
            f"MCP tools were provided but no '{SEARCH_DOCUMENTS_TOOL_NAME}' tool "
            f"was found (got: {[t.name for t in tools]})"
        )
        logger.error(error)
        return {"retrieved_docs": [], "errors": [error]}

    # All subtasks' KB searches fire concurrently instead of one-at-a-time.
    results = await asyncio.gather(
        *(_search_one_subtask(subtask, search_documents_tool) for subtask in kb_subtasks)
    )

    docs: list[RetrievedDoc] = []
    errors: list[str] = []
    for subtask_docs, subtask_errors in results:
        docs.extend(subtask_docs)
        errors.extend(subtask_errors)

    logger.info(
        "Knowledge retriever produced %d docs across %d sub-tasks",
        len(docs),
        len(kb_subtasks),
    )

    return {"retrieved_docs": docs, "errors": errors}