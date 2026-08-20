"""
Planner: takes the raw user query and decomposes it into SubTasks, each
tagged with which source(s) it needs (web / kb / both). Downstream fan-out
edges in graph.py route based on `kind`.
"""
import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from app.agent.model_router import ModelRouter
from app.agent.schemas import SubTask
from app.agent.state import ResearchState

logger = logging.getLogger("agent.nodes.planner")

SYSTEM_PROMPT = """You are a research planner. Given a user's research query, break it
into 3-8 concrete, independently-researchable sub-tasks. Each sub-task should be
answerable by web search, by an internal knowledge base, or both.

Respond with sub-tasks only — no preamble."""


class _PlanOutput(BaseModel):
    subtasks: list[SubTask]


def planner_node(state: ResearchState, router: ModelRouter) -> dict:
    query = state["query"]

    structured = router.with_structured_output(_PlanOutput)
    try:
        result: _PlanOutput = structured.invoke(
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=query)]
        )
        plan = result.subtasks
    except Exception as e:  # noqa: BLE001
        logger.error("Planner failed, falling back to a single combined sub-task: %s", e)
        plan = [SubTask(id="t1", description=query, kind="both")]

    logger.info("Plan: %s", json.dumps([t.model_dump() for t in plan], indent=2))
    return {"plan": plan, "model_used": router.last_model_used}
