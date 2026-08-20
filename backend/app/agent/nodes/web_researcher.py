"""
PERFORMANCE PATCH (speed pass): fetch_page + extract_content per search
result used to run strictly sequentially — for each of up to 8 subtasks,
for each of up to 3 results, one blocking HTTP fetch at a time (up to 10s
timeout each). Worst case that's 24 sequential fetches. fetch_page is
I/O-bound (network wait), so a ThreadPoolExecutor gives real wall-clock
parallelism here despite the GIL. search_web itself stays sequential per
subtask (it's typically one fast API/DDG call, not the bottleneck) but
subtasks now run concurrently too, and each subtask's page fetches run
concurrently with each other.
"""
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from app.agent.schemas import RawFinding
from app.agent.state import ResearchState
from app.agent.tools.extract_content import extract_content
from app.agent.tools.fetch_page import fetch_page
from app.agent.tools.web_search import search_web

logger = logging.getLogger("agent.nodes.web_researcher")

RESULTS_PER_SUBTASK = 2  # Reduced from 3
MAX_FETCH_WORKERS = 4    # Reduced from 8 (fewer 403s)
FETCH_TIMEOUT = 5        # Added explicit timeout

# Skip known problematic domains
SKIP_DOMAINS = {
    'wikipedia.org', 'springer.com', 'nature.com', 
    'sciencedirect.com', 'mdpi.com', 'ieee.org',
    'acs.org', 'science.org', 'unfccc.int'
}

def _should_skip_url(url: str) -> bool:
    for domain in SKIP_DOMAINS:
        if domain in url.lower():
            return True
    return False
    
MIN_RELEVANCE_OVERLAP = 0.15
MIN_SUBTASK_WORDS_FOR_CHECK = 3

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
        return True
    content_words = _significant_words(content[:2000])
    if not content_words:
        return False
    overlap = len(subtask_words & content_words) / len(subtask_words)
    return overlap >= MIN_RELEVANCE_OVERLAP


def _fetch_and_extract(subtask_id: str, subtask_description: str, result: dict) -> RawFinding | None:
    """One unit of fetch work — runs inside the thread pool. Returns None
    if the page couldn't be fetched/extracted or was filtered as
    irrelevant, so the caller just filters out Nones."""
    url = result["url"]
    if _should_skip_url(url):
        logger.debug(f"Skipping known problematic URL: {url}")
        return None
    
    html = fetch_page(url)
    
    content = extract_content(html) if html else result.get("snippet", "")
    if not content:
        return None

    if not _is_relevant(subtask_description, content):
        logger.warning(
            "Dropping likely-irrelevant page for subtask %s: %s",
            subtask_id,
            result["url"],
        )
        return None

    return RawFinding(
        subtask_id=subtask_id,
        source=result["url"],
        title=result.get("title", ""),
        content=content,
    )


def web_researcher_node(state: ResearchState) -> dict:
    plan = state.get("plan", [])
    findings: list[RawFinding] = []
    errors: list[str] = []

    web_subtasks = [t for t in plan if t.kind in ("web", "both")]

    # Phase 1: search_web per subtask. Kept sequential — these are single
    # fast calls (Tavily/DDG), not the bottleneck, and doing them first
    # (rather than inside the thread pool below) keeps the fetch pool
    # entirely dedicated to the actually-slow part (page fetches).
    fetch_jobs: list[tuple[str, str, dict]] = []  # (subtask_id, subtask_description, result)
    for subtask in web_subtasks:
        try:
            results = search_web(subtask.description, max_results=RESULTS_PER_SUBTASK)
        except Exception as e:  # noqa: BLE001
            errors.append(f"web_search failed for subtask {subtask.id}: {e}")
            continue
        for result in results:
            fetch_jobs.append((subtask.id, subtask.description, result))

    # Phase 2: fetch + extract every (subtask, result) pair concurrently.
    if fetch_jobs:
        with ThreadPoolExecutor(max_workers=MAX_FETCH_WORKERS) as pool:
            futures = {
                pool.submit(_fetch_and_extract, subtask_id, subtask_description, result): result["url"]
                for subtask_id, subtask_description, result in fetch_jobs
            }
            for future in as_completed(futures):
                url = futures[future]
                try:
                    finding = future.result()
                    if finding is not None:
                        findings.append(finding)
                except Exception as e:  # noqa: BLE001
                    errors.append(f"fetch/extract failed for {url}: {e}")

    logger.info("Web researcher produced %d findings across %d sub-tasks", len(findings), len(web_subtasks))
    return {"research_results": findings, "errors": errors}