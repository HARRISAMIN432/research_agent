import logging

from app.agent.schemas import RawFinding
from app.agent.state import ResearchState
from app.agent.tools.extract_content import extract_content
from app.agent.tools.fetch_page import fetch_page
from app.agent.tools.web_search import search_web

logger = logging.getLogger("agent.nodes.web_researcher")

RESULTS_PER_SUBTASK = 3

# Cheap relevance guard: below this fraction of overlap between the
# subtask's significant words and the fetched content's words, we assume the
# page isn't actually about the subtask (e.g. a dictionary definition page
# fetched because a search backend degraded and matched on one stray word
# like "explain" in "Explain the structure of the MCU") and drop it rather
# than pass it downstream as evidence. This is intentionally a fast, no-LLM
# heuristic, not a real relevance model — revisit if it starts rejecting
# genuinely relevant pages that just phrase things differently.
MIN_RELEVANCE_OVERLAP = 0.15
MIN_SUBTASK_WORDS_FOR_CHECK = 3  # skip the check for very short/vague subtasks

_STOPWORDS = {
    "the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "is", "are",
    "was", "were", "be", "been", "with", "as", "by", "at", "from", "that",
    "this", "it", "its", "their", "such", "into", "about", "which",
}


def _significant_words(text: str) -> set[str]:
    return {w for w in text.lower().split() if w.strip(".,()?!:;\"'") not in _STOPWORDS and len(w) > 2}


def _is_relevant(subtask_description: str, content: str) -> bool:
    subtask_words = _significant_words(subtask_description)
    if len(subtask_words) < MIN_SUBTASK_WORDS_FOR_CHECK:
        return True  # too little signal in the subtask itself to judge fairly
    content_words = _significant_words(content[:2000])  # head of content is enough
    if not content_words:
        return False
    overlap = len(subtask_words & content_words) / len(subtask_words)
    return overlap >= MIN_RELEVANCE_OVERLAP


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

            if not _is_relevant(subtask.description, content):
                logger.warning(
                    "Dropping likely-irrelevant page for subtask %s: %s",
                    subtask.id,
                    result["url"],
                )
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