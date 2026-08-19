"""
Knowledge retriever: for each sub-task tagged 'kb' or 'both', queries the
knowledge base.

Gap 1 fix (was: "MCP integration isn't actually true end-to-end yet"): this
node now calls the Research MCP Server's `search_documents` tool via a
LangChain tool object (loaded once at graph-build time by
`agent/mcp_client.get_research_mcp_tools()` and passed in here), instead of
calling `rag/retriever.py` directly. `rag/retriever.py` is still the thing
doing the actual pgvector query — it just does it inside the MCP server
process now (`research_mcp_server/db/vector_store.py` delegates to it),
not in-process here.

ASSUMPTION FLAGGED, please confirm: MCP tools from langchain_mcp_adapters
are async-native (their session is async), so this node is now `async def`.
I don't have smoke_test.py/run_review.py, so I don't know whether the
compiled graph is currently invoked with `.invoke()` (sync) or `.ainvoke()`
(async) elsewhere in the codebase. If those call sites use `.invoke()`,
they'll need to switch to `.ainvoke()`/`.astream()` once `tools` is passed
into build_graph() — LangGraph errors if an async node is run through the
sync entrypoint. Flagging rather than guessing which one is actually true
today.

Backwards-compat fallback: if no `tools` are supplied (e.g. existing tests,
or running without the MCP server up), this falls back to the old direct
`rag/retriever.py` call so nothing that depended on the old behavior breaks
silently. Once the MCP server is a hard requirement, delete the fallback
branch and make `tools` required.
"""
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


async def knowledge_retriever_node(state: ResearchState, tools: list | None = None) -> dict:
    plan = state.get("plan", [])
    docs: list[RetrievedDoc] = []
    errors: list[str] = []

    kb_subtasks = [t for t in plan if t.kind in ("kb", "both")]

    if tools is None:
        # Fallback path — MCP tools weren't passed in. Preserves the old
        # Phase 3-4 behavior rather than failing outright. See module
        # docstring: delete this branch once MCP is a hard requirement.
        logger.warning(
            "knowledge_retriever_node called without MCP tools — falling back to "
            "rag/retriever.py directly. MCP is not actually being used for this run."
        )
        from app.rag.retriever import retrieve

        for subtask in kb_subtasks:
            try:
                results = retrieve(subtask.description)
            except Exception as e:  # noqa: BLE001
                errors.append(f"knowledge retrieval failed for subtask {subtask.id}: {e}")
                continue
            for r in results:
                docs.append(
                    RetrievedDoc(
                        subtask_id=subtask.id,
                        source_path=r.source_path,
                        content=r.content,
                        distance=r.distance,
                    )
                )
        logger.info(
            "Knowledge retriever (fallback) produced %d docs across %d sub-tasks", len(docs), len(kb_subtasks)
        )
        return {"retrieved_docs": docs, "errors": errors}

    search_documents_tool = _find_tool(tools, SEARCH_DOCUMENTS_TOOL_NAME)
    if search_documents_tool is None:
        errors.append(
            f"MCP tools were provided but no '{SEARCH_DOCUMENTS_TOOL_NAME}' tool was found "
            f"among them (got: {[t.name for t in tools]})"
        )
        logger.error(errors[-1])
        return {"retrieved_docs": docs, "errors": errors}

    for subtask in kb_subtasks:
        try:
            # SearchDocumentsInput fields: query, top_k, category
            # (research_mcp_server/schemas.py). category is left unset —
            # SubTask doesn't currently carry a category filter.
            raw_result = await search_documents_tool.ainvoke({"query": subtask.description})
        except Exception as e:  # noqa: BLE001
            errors.append(f"knowledge retrieval (MCP) failed for subtask {subtask.id}: {e}")
            continue

        # search_documents returns SearchDocumentsOutput.model_dump():
        # {"results": [{"chunk_id", "document_id", "source_path", "category",
        # "content", "distance"}, ...]}. langchain_mcp_adapters tool results
        # can come back as the dict directly or as a JSON string depending on
        # adapter version — handle both rather than assuming one.
        result_dict = raw_result
        if isinstance(raw_result, str):
            import json

            try:
                result_dict = json.loads(raw_result)
            except json.JSONDecodeError:
                errors.append(f"could not parse search_documents result for subtask {subtask.id}: not JSON")
                continue

        for item in result_dict.get("results", []):
            docs.append(
                RetrievedDoc(
                    subtask_id=subtask.id,
                    source_path=item["source_path"],
                    content=item["content"],
                    distance=item["distance"],
                )
            )

    logger.info("Knowledge retriever (MCP) produced %d docs across %d sub-tasks", len(docs), len(kb_subtasks))
    return {"retrieved_docs": docs, "errors": errors}