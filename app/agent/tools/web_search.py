"""
search_web(query) -> list of {title, url, snippet}.

Uses Tavily if TAVILY_API_KEY is set (best results for agentic search — it's
built for this). Falls back to DuckDuckGo (no key needed, weaker results) so
the graph still runs with zero paid keys. Swap/extend providers here only —
nodes should never call a search SDK directly.
"""
import logging
import os

logger = logging.getLogger("agent.tools.web_search")


def search_web(query: str, max_results: int = 5) -> list[dict]:
    tavily_key = os.environ.get("TAVILY_API_KEY")
    if tavily_key:
        return _search_tavily(query, max_results, tavily_key)
    return _search_duckduckgo(query, max_results)


def _search_tavily(query: str, max_results: int, api_key: str) -> list[dict]:
    from tavily import TavilyClient

    client = TavilyClient(api_key=api_key)
    response = client.search(query=query, max_results=max_results)
    return [
        {"title": r.get("title", ""), "url": r["url"], "snippet": r.get("content", "")}
        for r in response.get("results", [])
    ]


def _search_duckduckgo(query: str, max_results: int) -> list[dict]:
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        logger.error("Neither TAVILY_API_KEY nor duckduckgo_search available — no search backend.")
        return []

    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=max_results))
    return [
        {"title": r.get("title", ""), "url": r.get("href", ""), "snippet": r.get("body", "")}
        for r in results
    ]
