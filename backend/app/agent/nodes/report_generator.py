"""
Report generator with parallel chunk processing, caching, and optimized prompts.
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional
import threading
import hashlib
from functools import lru_cache

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.model_router import ModelRouter
from app.agent.schemas import Evidence
from app.agent.state import ResearchState

logger = logging.getLogger("agent.nodes.report_generator")

# Configuration
CHUNK_SIZE = 20  # Increased from 15 (more evidence per chunk = fewer chunks)
MAX_WORKERS = 4  # Reduced from 8 to avoid rate limits
MAX_TOKENS_ESTIMATE = 100000  # Increased slightly
CHUNK_TIMEOUT = 90  # Reduced from 120
SYNTHESIS_TIMEOUT = 60

# Thread-local storage for router instances
_thread_local = threading.local()

# Simple report cache
_report_cache: Dict[str, tuple[float, str]] = {}
CACHE_TTL = 3600  # 1 hour

# Optimized prompts - shorter but maintain quality
SYSTEM_PROMPT = """You are a senior research analyst producing a VERIFICATION-GRADE report — 
your differentiator vs. a generic summary is that every claim is traceable to confidence-scored evidence.

STRUCTURE:
# [Professional Title]

## 1. Executive Summary & Verdict Dashboard
- 4-6 sentences directly answering the query
- Evidence Scorecard:
  * Total Claims: [count]
  * Verified (confidence >= 0.8): [count]
  * Moderate confidence (0.6-0.8): [count]
  * Contested/Insufficient (< 0.6): [count]
  * Corroborated by 2+ independent sources: [count]

## 2. Thematic Analysis
- 2-5 thematic subsections grouped by theme, NOT by source
- For each claim: state it, then tag it inline as (confidence: 0.XX, corroboration: N sources)
- Cite every source used: [source: <source>]
- Explicitly call out where sources AGREE vs. where only one source supports a claim

## 3. Contested Claims
- MUST list every claim with confidence < 0.6 or supports_claim=False, verbatim, with its confidence score
- Explain WHY it's contested (conflicting sources, insufficient passage, weak quote match)
- If this section would be empty, state explicitly: "No claims fell below the confidence threshold in this pass."

## 4. Key Takeaways
- Bulleted, each takeaway tagged with the confidence tier of the claims backing it

## 5. Strategic Implications (R&D Lens)
- What this evidence implies for build-vs-buy decisions, if applicable
- Notable gaps: subtopics the query asked about where evidence coverage was thin or absent
- Time-sensitivity: flag any claims that are likely to date quickly (fast-moving tech/market claims) vs. stable

RULES:
- Only state claims where supports_claim is true in sections 1-2
- Never omit a confidence number when citing a claim
- Address revision_notes if present
- Do not write generic domain background not grounded in the provided evidence — if evidence is thin on a subtopic, say so rather than filling in from general knowledge"""

CHUNK_SYSTEM_PROMPT = """Write a focused thematic section for a verification-grade research report.

Create a professional heading (e.g., "## 2.1 Topic Analysis").
For EVERY claim in this chunk: state it, tag inline with (confidence: 0.XX), and cite [source: <source>].
If a claim's confidence < 0.6, still include it here but flag [Low Confidence] AND explain briefly why.
If two+ pieces of evidence in this chunk support the same underlying fact, explicitly say "corroborated by N sources."
Write thorough analysis (150+ words). Focus ONLY on evidence in this chunk — do not add outside knowledge."""

SYNTHESIS_SYSTEM_PROMPT = """Synthesize these report sections into a complete final report.

Combine sections smoothly, remove redundancies.
Add Executive Summary (## 1. Executive Summary) and Key Takeaways (## 4. Key Takeaways).
Preserve all citations [source: <source>].
Output a cohesive, professional report."""


def _get_cache_key(query: str, evidence_count: int, evidence_hash: str) -> str:
    """Generate cache key for report."""
    return hashlib.md5(f"{query}:{evidence_count}:{evidence_hash}".encode()).hexdigest()


def _get_evidence_hash(evidence: List[Evidence]) -> str:
    """Generate hash of evidence for caching."""
    # Only hash first 10 items to keep it fast
    sample = evidence[:10]
    text = "".join(f"{e.claim}:{e.supports_claim}:{e.confidence:.2f}" for e in sample)
    return hashlib.md5(text.encode()).hexdigest()


def _get_thread_router(router: ModelRouter) -> ModelRouter:
    """Get or create a router instance for the current thread."""
    if not hasattr(_thread_local, "router"):
        _thread_local.router = ModelRouter(
            primary=router.groq,
            fallback=router.gemini
        )
    return _thread_local.router

def _corroboration_counts(evidence: List[Evidence]) -> Dict[str, int]:
    """Count how many distinct sources support each claim_id."""
    from collections import defaultdict
    sources_by_claim = defaultdict(set)
    for e in evidence:
        if e.supports_claim and e.source:
            sources_by_claim[e.claim_id].add(e.source)
    return {cid: len(srcs) for cid, srcs in sources_by_claim.items()}


def _format_evidence_batch(evidence_batch: List[Evidence], corroboration: Dict[str, int] = None) -> str:
    corroboration = corroboration or {}
    lines = []
    for e in evidence_batch:
        verdict = "✓" if e.supports_claim else "✗"
        corr = corroboration.get(e.claim_id, 1)
        lines.append(
            f"- {e.claim}\n"
            f"  [{verdict}] confidence: {e.confidence:.2f} | corroboration: {corr} source(s) | source: {e.source}"
        )
    return "\n".join(lines) if lines else "(no evidence)"


def _should_chunk(evidence: List[Evidence]) -> bool:
    """Determine if we need chunking based on evidence count."""
    return len(evidence) > CHUNK_SIZE

def _extract_text(content) -> str:
    """Normalize LangChain message content to plain text — some providers
    (Gemini especially) return a list of content blocks instead of a str."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content) if content else ""


def _generate_chunk(
    query: str,
    evidence_batch: List[Evidence],
    chunk_num: int,
    total_chunks: int,
    router: ModelRouter,
    revision_notes: str = None,
) -> Dict[str, Any]:
    """
    Generate a report section for a chunk of evidence.
    """
    thread_router = _get_thread_router(router)
    
    evidence_block = _format_evidence_batch(evidence_batch)
    supported_count = sum(1 for e in evidence_batch if e.supports_claim)
    
    # Extract topic from evidence for heading
    topics = set()
    for e in evidence_batch[:5]:  # Sample first 5
        words = e.claim.split()[:4]
        if words:
            topics.add(" ".join(words[:2]))
    
    topic = list(topics)[0] if topics else "Analysis"
    topic_heading = f"## 2.{chunk_num} {topic.title()} Analysis"

    user_content = (
        f"Query: {query}\n\n"
        f"Section: {topic_heading}\n"
        f"Evidence ({supported_count} supported):\n{evidence_block}"
    )
    if revision_notes:
        user_content += f"\n\nRevision: {revision_notes}"

    try:
        response = thread_router.invoke(
            [
                SystemMessage(content=CHUNK_SYSTEM_PROMPT),
                HumanMessage(content=user_content),
            ]
        )
        draft = _extract_text(response.content)
        
        if not draft.strip().startswith("##"):
            draft = f"{topic_heading}\n\n{draft}"
            
        return {
            "success": True,
            "chunk_num": chunk_num,
            "content": draft,
            "evidence_count": len(evidence_batch),
            "model_used": thread_router.last_model_used,
        }
    except Exception as e:
        logger.error(f"Chunk {chunk_num} failed: {e}")
        return {
            "success": False,
            "chunk_num": chunk_num,
            "content": f"{topic_heading}\n\nError: {str(e)}",
            "error": str(e),
        }


def _create_balanced_chunks(evidence: List[Evidence]) -> List[List[Evidence]]:
    """Create balanced chunks from evidence."""
    chunks = []
    chunk_size = max(5, min(CHUNK_SIZE, len(evidence) // 2 + 1))
    
    for i in range(0, len(evidence), chunk_size):
        chunks.append(evidence[i:i+chunk_size])
    
    return chunks


def _generate_parallel_chunks(
    query: str,
    chunks: List[List[Evidence]],
    router: ModelRouter,
    revision_notes: str = None,
    max_workers: int = MAX_WORKERS,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generate all chunks in parallel."""
    successful = []
    failed = []
    total_chunks = len(chunks)
    
    logger.info(f"Generating {total_chunks} chunks with {min(max_workers, total_chunks)} workers")
    
    with ThreadPoolExecutor(max_workers=min(max_workers, total_chunks)) as executor:
        future_to_chunk = {
            executor.submit(
                _generate_chunk,
                query,
                chunk,
                i + 1,
                total_chunks,
                router,
                revision_notes,
            ): i
            for i, chunk in enumerate(chunks)
        }
        
        for future in as_completed(future_to_chunk):
            chunk_index = future_to_chunk[future]
            try:
                result = future.result(timeout=CHUNK_TIMEOUT)
                if result["success"]:
                    successful.append(result)
                    logger.debug(f"Chunk {result['chunk_num']} completed")
                else:
                    failed.append(result)
                    logger.warning(f"Chunk {result['chunk_num']} failed")
            except Exception as e:
                logger.error(f"Chunk {chunk_index + 1} timed out: {e}")
                failed.append({
                    "success": False,
                    "chunk_num": chunk_index + 1,
                    "content": f"## Section {chunk_index + 1}\n\nError: timeout",
                    "error": str(e),
                })
    
    successful.sort(key=lambda x: x["chunk_num"])
    failed.sort(key=lambda x: x["chunk_num"])
    
    return successful, failed


def _synthesize_report(
    query: str,
    successful_chunks: List[Dict[str, Any]],
    all_evidence: List[Evidence],
    router: ModelRouter,
    revision_notes: str = None,
) -> str:
    """Synthesize chunks into final report."""
    combined_sections = "\n\n".join(c["content"] for c in successful_chunks)
    
    # Build evidence summary
    total = len(all_evidence)
    supported = sum(1 for e in all_evidence if e.supports_claim)
    
    evidence_summary = _format_evidence_batch(all_evidence[:10])  # Only show first 10
    if len(all_evidence) > 10:
        evidence_summary += f"\n... and {len(all_evidence) - 10} more items"

    user_content = (
        f"Query: {query}\n\n"
        f"Evidence: {supported}/{total} verified\n\n"
        f"Sections to synthesize:\n{combined_sections}\n\n"
        f"Full evidence summary:\n{evidence_summary}"
    )
    if revision_notes:
        user_content += f"\n\nRevision: {revision_notes}"

    try:
        response = router.invoke(
            [
                SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
                HumanMessage(content=user_content),
            ],
            timeout=SYNTHESIS_TIMEOUT
        )
        return _extract_text(response.content)
    except Exception as e:
        logger.warning(f"Synthesis failed: {e}, using fallback")
        # Fallback: combine chunks with basic structure
        return f"# Research Report\n\n## 1. Executive Summary\n\nReport generated from {supported}/{total} verified claims.\n\n{combined_sections}\n\n## 4. Key Takeaways\n\n- Based on {total} claims evaluated"


def _generate_single_report(state: ResearchState, router: ModelRouter) -> dict:
    """Single-call report generation for small evidence sets."""
    evidence = state.get("evidence", [])
    evidence_block = _format_evidence_batch(evidence)
    supported_count = sum(1 for e in evidence if e.supports_claim)
    revision_notes = state.get("revision_notes")

    user_content = (
        f"Query: {state['query']}\n\n"
        f"Evidence ({supported_count} supported):\n{evidence_block}"
    )
    if revision_notes:
        user_content += f"\n\nRevision: {revision_notes}"

    try:
        response = router.invoke(
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_content)]
        )
        return {"report_draft": _extract_text(response.content), "model_used": router.last_model_used}
    except Exception as e:
        logger.error("Report generation failed: %s", e)
        return {"report_draft": f"Report generation failed: {e}", "model_used": None}


def report_generator_node(state: ResearchState, router: ModelRouter) -> dict:
    """Main entry point with caching and chunking."""
    start_time = time.time()
    evidence = state.get("evidence", [])
    query = state["query"]
    revision_notes = state.get("revision_notes")
    
    if not evidence:
        return {
            "report_draft": "# Research Report\n\nNo evidence was gathered.",
            "model_used": router.last_model_used
        }
    
    # Check cache
    evidence_hash = _get_evidence_hash(evidence)
    cache_key = _get_cache_key(query, len(evidence), evidence_hash)
    
    if cache_key in _report_cache:
        timestamp, cached_report = _report_cache[cache_key]
        if time.time() - timestamp < CACHE_TTL:
            logger.info(f"Returning cached report ({len(evidence)} evidence items)")
            return {"report_draft": cached_report, "model_used": "cache"}
    
    # Decide if chunking needed
    if not _should_chunk(evidence):
        logger.info(f"Generating single report ({len(evidence)} items)")
        result = _generate_single_report(state, router)
    else:
        logger.info(f"Chunking {len(evidence)} evidence items")
        
        # Group evidence by subtask for organization
        claim_to_subtask = {
            claim.id: claim.subtask_id 
            for claim in state.get("claims", [])
        }
        
        grouped = {}
        for e in evidence:
            subtask_id = claim_to_subtask.get(e.claim_id, "unknown")
            grouped.setdefault(subtask_id, []).append(e)
        
        # Create balanced chunks
        all_chunks = []
        for ev_list in grouped.values():
            all_chunks.extend(_create_balanced_chunks(ev_list))
        
        if len(all_chunks) <= 1:
            return _generate_single_report(state, router)
        
        # Generate chunks in parallel
        successful, failed = _generate_parallel_chunks(
            query=query,
            chunks=all_chunks,
            router=router,
            revision_notes=revision_notes,
            max_workers=min(MAX_WORKERS, len(all_chunks)),
        )
        
        if not successful:
            logger.warning("All chunks failed, falling back to single report")
            return _generate_single_report(state, router)
        
        if len(successful) == 1:
            draft = successful[0]["content"]
            if not draft.strip().startswith("#"):
                draft = f"# Research Report\n\n{draft}"
            result = {"report_draft": draft, "model_used": successful[0].get("model_used")}
        else:
            # Synthesize
            logger.info(f"Synthesizing {len(successful)} chunks")
            final_report = _synthesize_report(
                query=query,
                successful_chunks=successful,
                all_evidence=evidence,
                router=router,
                revision_notes=revision_notes,
            )
            result = {"report_draft": final_report, "model_used": router.last_model_used}
    
    # Cache result
    draft = result.get("report_draft")
    if draft and len(draft) > 200:
        _report_cache[cache_key] = (time.time(), draft)
        # Limit cache size
        if len(_report_cache) > 50:
            oldest = min(_report_cache.keys(), key=lambda k: _report_cache[k][0])
            del _report_cache[oldest]
    
    elapsed = time.time() - start_time
    logger.info(f"Report generation completed in {elapsed:.2f}s")
    
    return result