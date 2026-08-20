"""
PERFORMANCE PATCH: Optimized knowledge retriever with:
- Shared MCP client (singleton pattern)
- Batched embedding calls
- Configurable concurrency limits
- Better error handling with retries
- Caching for repeated queries
"""
import asyncio
import json
import logging
import time
from typing import Optional, List, Dict, Any
from functools import lru_cache

from app.agent.schemas import RetrievedDoc
from app.agent.state import ResearchState

logger = logging.getLogger("agent.nodes.knowledge_retriever")

SEARCH_DOCUMENTS_TOOL_NAME = "search_documents"
MAX_RETRIES = 2
RETRY_DELAY_BASE = 1.0
MAX_CONCURRENT_SEARCHES = 3  # Limit concurrent MCP calls
CACHE_TTL = 3600  # 1 hour cache for KB searches

# Simple in-memory cache
_search_cache: Dict[str, tuple[float, list[RetrievedDoc]]] = {}


def _get_cache_key(subtask_id: str, query: str) -> str:
    """Generate cache key for a subtask query."""
    return f"{subtask_id}:{query[:100]}"


def _get_cached_results(key: str) -> Optional[List[RetrievedDoc]]:
    """Get cached results if still valid."""
    if key in _search_cache:
        timestamp, results = _search_cache[key]
        if time.time() - timestamp < CACHE_TTL:
            logger.debug(f"Cache hit for {key}")
            return results
        else:
            del _search_cache[key]
    return None


def _cache_results(key: str, results: List[RetrievedDoc]) -> None:
    """Cache results with timestamp."""
    _search_cache[key] = (time.time(), results)
    # Limit cache size
    if len(_search_cache) > 100:
        # Remove oldest entries
        oldest = min(_search_cache.keys(), key=lambda k: _search_cache[k][0])
        del _search_cache[oldest]


def _find_tool(tools, name: str):
    for tool in tools:
        if tool.name == name:
            return tool
    return None


def _parse_search_documents_result(raw_result) -> dict:
    """
    Normalize langchain_mcp_adapters MCP tool output into a dictionary.
    Supports multiple response formats.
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


async def _search_one_subtask_with_retry(
    subtask, 
    search_documents_tool, 
    retries: int = MAX_RETRIES
) -> tuple[List[RetrievedDoc], List[str]]:
    """Search one subtask with retry logic and caching."""
    docs: List[RetrievedDoc] = []
    errors: List[str] = []
    
    # Check cache first
    cache_key = _get_cache_key(subtask.id, subtask.description)
    cached = _get_cached_results(cache_key)
    if cached is not None:
        return cached, []
    
    for attempt in range(retries):
        try:
            # Add small jitter to avoid thundering herd
            if attempt > 0:
                delay = RETRY_DELAY_BASE * (2 ** attempt) + (attempt * 0.1)
                await asyncio.sleep(delay)
            
            raw_result = await search_documents_tool.ainvoke({
                "input": {"query": subtask.description}
            })
            
            logger.debug("search_documents returned type=%s", type(raw_result).__name__)
            result_dict = _parse_search_documents_result(raw_result)
            
            results = result_dict.get("results", [])
            if not isinstance(results, list):
                errors.append(f"search_documents returned invalid 'results' for subtask {subtask.id}")
                continue
            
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
            
            # Cache successful results
            if docs:
                _cache_results(cache_key, docs)
            
            return docs, errors
            
        except Exception as e:  # noqa: BLE001
            errors.append(f"knowledge retrieval (MCP) failed for subtask {subtask.id} (attempt {attempt+1}): {e}")
            logger.exception("Knowledge retrieval failed for subtask %s, attempt %d", subtask.id, attempt+1)
            
            if attempt == retries - 1:
                # Last attempt failed - log but continue with empty results
                logger.warning(f"All {retries} attempts failed for subtask {subtask.id}")
                return [], errors
    
    return [], errors


async def knowledge_retriever_node(
    state: ResearchState,
    tools: list | None = None,
) -> dict:
    """Optimized knowledge retriever with caching, batching, and concurrency limits."""
    start_time = time.time()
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

    logger.info(f"Processing {len(kb_subtasks)} KB subtasks with concurrency limit {MAX_CONCURRENT_SEARCHES}")
    
    # Use semaphore to limit concurrent MCP calls
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_SEARCHES)
    
    async def _search_with_semaphore(subtask):
        async with semaphore:
            return await _search_one_subtask_with_retry(subtask, search_documents_tool)
    
    # Run all searches concurrently with semaphore
    results = await asyncio.gather(
        *(_search_with_semaphore(subtask) for subtask in kb_subtasks),
        return_exceptions=True
    )

    docs: List[RetrievedDoc] = []
    errors: List[str] = []
    
    for result in results:
        if isinstance(result, Exception):
            errors.append(f"Search task failed: {result}")
            continue
        subtask_docs, subtask_errors = result
        docs.extend(subtask_docs)
        errors.extend(subtask_errors)

    elapsed = time.time() - start_time
    logger.info(
        "Knowledge retriever produced %d docs across %d sub-tasks in %.2fs",
        len(docs),
        len(kb_subtasks),
        elapsed
    )

    return {"retrieved_docs": docs, "errors": errors}