"""
Web researcher: for each sub-task tagged 'web' or 'both', searches, fetches,
and extracts content into RawFinding objects. The agent decides how many
results to actually fetch per sub-task (fetching every search hit is wasteful
and slow) — kept simple here as "top N", swap for an LLM relevance filter
later if search quality needs it.
"""
import logging

from app.agent.schemas import RawFinding
from app.agent.state import ResearchState
from app.agent.tools.extract_content import extract_content
from app.agent.tools.fetch_page import fetch_page
from app.agent.tools.web_search import search_web

logger = logging.getLogger("agent.nodes.web_researcher")

RESULTS_PER_SUBTASK = 3


def web_researcher_node(state: ResearchState) -> dict:
    plan = state.get("plan", [])
    findings: list[RawFinding] = []
    errors: list[str] = []

    web_subtasks = [t for t in plan if t.kind in ("web", "both")]
    for subtask in web_subtasks:
        try:
            results = search_web(subtask.description, max_results=RESULTS_PER_SUBTASK)
        except Exception as e:  # noqa: BLE001
            errors.append(f"web_search failed for subtask {subtask.id}: {e}")
            continue

        for result in results:
            html = fetch_page(result["url"])
            content = extract_content(html) if html else result.get("snippet", "")
            if not content:
                continue
            findings.append(
                RawFinding(
                    subtask_id=subtask.id,
                    source=result["url"],
                    title=result.get("title", ""),
                    content=content,
                )
            )

    logger.info("Web researcher produced %d findings across %d sub-tasks", len(findings), len(web_subtasks))
    return {"research_results": findings, "errors": errors}
