r"""
Graph wiring for Phases 2-6:

    planner --> web_researcher   --\
             \-> knowledge_retriever -> evidence_verifier --(low-confidence? loop)--> gather_more_evidence --\
                                                            \--(else)--> report_generator                    |
                                                                              |                    (back to) evidence_verifier
                                                                              v
                                                                        human_review (interrupt)
                                                                        /      |       \
                                                                 approved   revise    rejected
                                                                    |          |          |
                                                                   END  report_generator END

Retry loop note: the first pass fans out from planner to web_researcher AND
knowledge_retriever in parallel (real fan-out/fan-in into evidence_verifier).
The retry path (evidence_verifier -> gather_more_evidence -> evidence_verifier)
deliberately does NOT re-enter that fan-out — it runs both node functions
sequentially inside one node (see gather_more_evidence_node) so the loop can
never depend on LangGraph re-blocking on a sibling branch that already
completed. This was previously an open question (see git history / GAPS.md);
resolved by applying fallback fix (b) from the original comment here.

Phase 6 (MCP): agent/mcp_client.py loads Research MCP Server tools and swaps
them in for agent/tools/* and rag/retriever.py — see that file's docstring
for exactly what gets replaced. build_graph() takes an optional
tools_provider so the swap doesn't require editing this file.
"""
import asyncio
import logging
import time

from langgraph.graph import END, StateGraph

from app.agent.model_router import ModelRouter
from app.agent.nodes.evidence_verifier import evidence_verifier_node
from app.agent.nodes.human_review import human_review_node
from app.agent.nodes.knowledge_retriever import knowledge_retriever_node
from app.agent.nodes.planner import planner_node
from app.agent.nodes.report_generator import report_generator_node
from app.agent.nodes.web_researcher import web_researcher_node
from app.agent.state import ResearchState

logger = logging.getLogger("agent.graph")

MAX_VERIFICATION_PASSES = 2  # cap re-research loops so a stubborn low-confidence claim can't loop forever


def _with_timing(name: str, fn):
    """Wrap a node function (sync or async) so its OWN partial state update
    carries its wall-clock duration in state['node_durations'][name].

    Fixes the flagged limitation that api/routes.py's duration_ms was
    measured as the gap between consecutive graph.astream() chunks — for
    the planner's fan-out step (web_researcher + knowledge_retriever running
    concurrently), that gap is the max of both nodes' real durations, not
    either one's individual time. Timing the node itself, at the point it
    actually runs, is correct regardless of how LangGraph batches updates
    into streamed chunks.

    gather_more_evidence_node is timed as one unit here (it internally runs
    web_researcher_node + knowledge_retriever_node sequentially) — it isn't
    unwrapped into two separate timings since it's one logical retry-pass
    node, not the original fan-out.
    """
    if asyncio.iscoroutinefunction(fn):
        async def wrapped(state):
            start = time.monotonic()
            result = await fn(state)
            result = dict(result)
            result["node_durations"] = {name: (time.monotonic() - start) * 1000}
            return result
        return wrapped

    def wrapped(state):
        start = time.monotonic()
        result = fn(state)
        result = dict(result)
        result["node_durations"] = {name: (time.monotonic() - start) * 1000}
        return result
    return wrapped


async def gather_more_evidence_node(state: ResearchState, tools: list | None = None) -> dict:
    """Retry-path node used only on the loop back from evidence_verifier.

    Resolves the fan-in deadlock risk flagged in the module docstring below:
    evidence_verifier has two predecessors (web_researcher AND
    knowledge_retriever), so looping back through only one of them risked
    LangGraph re-blocking on the other for the second superstep. Fix (b) from
    the flagged comment: merge both branches into a single node for the retry
    path instead of re-entering the original two-node fan-out. Reuses the
    existing node functions as-is, just calls them sequentially in-process
    and merges their partial updates.

    async because knowledge_retriever_node is now async (Gap 1 fix — it
    calls the MCP search_documents tool). web_researcher_node is assumed
    still sync since nothing here changed it; called directly. Flagging
    that assumption since I haven't seen web_researcher.py.

    The initial pass still uses the real fan-out (planner -> both nodes in
    parallel) — only the retry path is collapsed, so first-pass behavior and
    performance are unchanged.
    """
    # Run both researcher branches concurrently to optimize retry path execution time
    web_task = asyncio.to_thread(web_researcher_node, state)
    kb_task = knowledge_retriever_node(state, tools=tools)

    web_update, kb_update = await asyncio.gather(web_task, kb_task)

    merged: dict = {}
    for update in (web_update, kb_update):
        for key, value in update.items():
            if key in merged and isinstance(merged[key], list) and isinstance(value, list):
                merged[key] = merged[key] + value
            else:
                merged[key] = value

    logger.info("gather_more_evidence_node: concurrently ran and merged web_researcher + knowledge_retriever for retry pass")
    return merged


def route_after_verification(state: ResearchState) -> str:
    low_confidence = state.get("low_confidence_claim_ids", [])
    pass_number = state.get("verification_pass", 0)

    if low_confidence and pass_number < MAX_VERIFICATION_PASSES:
        logger.info(
            "%d low-confidence claims after pass %d, looping back to research",
            len(low_confidence),
            pass_number,
        )
        return "gather_more_evidence"

    return "report_generator"


def route_after_review(state: ResearchState) -> str:
    decision = state.get("human_decision")
    if decision == "revise":
        return "report_generator"
    return "end"  # covers "approved" and "rejected" — both are terminal, final_report distinguishes them


def build_graph(router: ModelRouter | None = None, checkpointer=None, tools: list | None = None):
    """checkpointer is required for human_review's interrupt() to be resumable
    across processes — pass one from agent/checkpointer.py in real use.
    Omitting it (e.g. in tests) makes interrupt() only resumable within the
    same process/invoke call, which is fine for testing earlier phases but
    not for exercising Phase 5 realistically.

    tools: pre-loaded MCP tools from agent.mcp_client.get_research_mcp_tools()
    (call that once, at graph-build time, per its own docstring — it's
    async, so awaiting it has to happen before build_graph() is called; it
    is NOT awaited inside build_graph()). Passed through to
    knowledge_retriever_node and gather_more_evidence_node. If omitted,
    knowledge_retriever_node falls back to calling rag/retriever.py
    directly (old Phase 3-4 behavior) — see its module docstring. This is
    the tools_provider promised in the module docstring above; it wasn't
    actually implemented until this change (Gap 1 fix).

    NOTE (flagged, unverified): knowledge_retriever_node and
    gather_more_evidence_node are now `async def` because MCP tool calls are
    async. planner/web_researcher/evidence_verifier/report_generator/
    human_review are assumed still sync. A graph with a mix of sync and
    async nodes must be driven with `.ainvoke()`/`.astream()`, not
    `.invoke()` — check smoke_test.py/run_review.py and update their call
    sites if they currently use the sync entrypoint.
    """
    router = router or ModelRouter()

    async def _knowledge_retriever(state):
        # LangGraph detects async nodes via iscoroutinefunction — a lambda
        # wrapping an async call wouldn't be awaited, so this has to be a
        # real async def, not `lambda state: knowledge_retriever_node(...)`.
        return await knowledge_retriever_node(state, tools=tools)

    async def _gather_more_evidence(state):
        return await gather_more_evidence_node(state, tools=tools)

    graph = StateGraph(ResearchState)

    graph.add_node("planner", _with_timing("planner", lambda state: planner_node(state, router)))
    graph.add_node("web_researcher", _with_timing("web_researcher", web_researcher_node))
    graph.add_node("knowledge_retriever", _with_timing("knowledge_retriever", _knowledge_retriever))
    graph.add_node("evidence_verifier", _with_timing("evidence_verifier", lambda state: evidence_verifier_node(state, router)))
    graph.add_node("report_generator", _with_timing("report_generator", lambda state: report_generator_node(state, router)))
    graph.add_node("human_review", _with_timing("human_review", human_review_node))
    graph.add_node("gather_more_evidence", _with_timing("gather_more_evidence", _gather_more_evidence))

    graph.set_entry_point("planner")

    # fan-out: both research nodes run off the planner's output (first pass only)
    graph.add_edge("planner", "web_researcher")
    graph.add_edge("planner", "knowledge_retriever")

    # fan-in: LangGraph runs evidence_verifier once both branches have completed
    graph.add_edge("web_researcher", "evidence_verifier")
    graph.add_edge("knowledge_retriever", "evidence_verifier")

    graph.add_conditional_edges(
        "evidence_verifier",
        route_after_verification,
        {"gather_more_evidence": "gather_more_evidence", "report_generator": "report_generator"},
    )

    # Retry path (fix applied, see gather_more_evidence_node docstring above):
    # loops through a single merged node instead of re-entering the
    # web_researcher/knowledge_retriever fan-out, so there's no dependency on
    # LangGraph not re-blocking on the sibling branch for the second pass.
    graph.add_edge("gather_more_evidence", "evidence_verifier")

    graph.add_edge("report_generator", "human_review")

    graph.add_conditional_edges(
        "human_review",
        route_after_review,
        {"report_generator": "report_generator", "end": END},
    )

    return graph.compile(checkpointer=checkpointer)