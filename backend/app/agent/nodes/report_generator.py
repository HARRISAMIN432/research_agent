"""
Report generator with parallel chunk processing to avoid API token limits
and maximize throughput.
"""
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any
import threading

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.model_router import ModelRouter
from app.agent.schemas import Evidence
from app.agent.state import ResearchState

logger = logging.getLogger("agent.nodes.report_generator")

# Configuration
CHUNK_SIZE = 15  # Number of evidence items per chunk
MAX_WORKERS = 8  # Maximum parallel API calls
MAX_TOKENS_ESTIMATE = 80000  # Safe threshold for most models
CHUNK_TIMEOUT = 120  # Seconds per chunk

# Thread-local storage for router instances (each thread needs its own)
_thread_local = threading.local()

SYSTEM_PROMPT = """You are a senior elite research analyst. Write a comprehensive, highly rigorous, and professional corporate-academic research report strictly grounded in verified evidence.

STRUCTURE AND SUBHEADINGS (You MUST use this exact structural outline):
# [Formal Professional Title (derived from the query)]

## 1. Executive Summary & Verdict Dashboard
- Provide a high-level summary (4-6 sentences) answering the query directly with an objective, analytical verdict.
- Include a bulleted "Evidence Scorecard" summarizing:
  * Total Claims Evaluated: [count]
  * Fully Verified: [count]
  * Contested / Insufficiently Supported: [count]

## 2. In-Depth Thematic Analysis
Divide this section into professional, custom thematic subheadings based on the nature of the query (e.g., "## 2.1 Technical Architecture & Capabilities", "## 2.2 Market & Financial Performance", "## 2.3 Regulatory & Security Implications").
- For each thematic section (e.g., 2.1, 2.2), write deep, analytical prose integrating all related claims.
- CRITICAL: Each thematic subsection MUST be at least 200 words of thorough, detailed analysis. Expand on the context, background, and significance of each verified claim to meet this length.
- Never compress multiple distinct claims into a single sentence.
- Cite the source inline after each claim using standard bracketed format: `... [source: <source>]`.
- Flag any claim with confidence below 0.6 with a prefix: `[Low Confidence Claim]`.

## 3. Discrepancies & Contested Statements
- Group all claims where `supports_claim` is false or verdict is contradicted/insufficient.
- Detail exactly what was claimed vs. what the sources actually state, noting why they are contested or lack sufficient verification. This section MUST be at least 200 words of analysis if contested claims are present.

## 4. Key Takeaways & Outlook
- Provide a concise, bulleted list of the most critical strategic takeaways and their broader implications.

EVIDENCE RULES:
- Only state a claim as a fact if supports_claim is true.
- If revision_notes are provided, address them directly in the draft."""

# Chunk-specific prompt - focus on specific evidence subset
CHUNK_SYSTEM_PROMPT = """You are writing a focused analytical section of an elite research report based on a subset of evidence.
You will receive a query and a focused set of claims/evidence.

Write a deep, highly professional thematic section that:
1. Covers ALL evidence provided in this chunk.
2. Uses a professional thematic heading, e.g., "## 2.1 Technical Architecture & Capabilities" or "## 2.2 Financial & Strategic Analysis" (customized to the topic).
3. Follows the same evidence rules (cite sources using `... [source: <source>]`, flag low confidence).
4. CRITICAL: The section content MUST be at least 200 words of thorough analysis. Explain the background context and strategic implications of each claim in detail.
5. Is self-contained but doesn't include executive summary or key takeaways (those will be handled in synthesis).

Focus ONLY on the evidence provided in this chunk."""

# Synthesis prompt - combines chunks into final report
SYNTHESIS_SYSTEM_PROMPT = """You are a senior report synthesizer. You will receive:
1. A research query
2. Multiple section drafts from a report (each already has proper markdown headings)
3. The full evidence list for context

Combine these sections into a complete, cohesive, and elite final research report matching this layout:
# [Formal Professional Title]

## 1. Executive Summary & Verdict Dashboard
- High-level verdict/summary (4-6 sentences).
- Bulleted Evidence Scorecard:
  * Total Claims Evaluated: [count]
  * Fully Verified: [count]
  * Contested / Insufficiently Supported: [count]

## 2. In-Depth Thematic Analysis
- Include all the section drafts here. Ensure logical ordering (e.g. 2.1, 2.2, 2.3), remove redundancies, and write smooth transitions between them.
- CRITICAL: Ensure each thematic section (e.g. 2.1, 2.2) maintains its depth and is at least 200 words.

## 3. Discrepancies & Contested Statements
- Detail any contradicted or insufficient claims, contrasting the claim against what the evidence actually says. Ensure this section is at least 200 words if contested claims are present.

## 4. Key Takeaways & Outlook
- Bulleted strategic takeaways.

Ensure all inline citations `[source: <source>]` are preserved exactly. Ensure the report has a formal, objective, and analytical tone."""


def _get_thread_router(router: ModelRouter) -> ModelRouter:
    """Get or create a router instance for the current thread."""
    if not hasattr(_thread_local, "router"):
        # Create a new router instance for this thread
        # This ensures each thread has its own connection
        _thread_local.router = ModelRouter(
            primary=router.groq,
            fallback=router.gemini
        )
    return _thread_local.router


def _estimate_tokens(text: str) -> int:
    """Rough token estimation (4 chars per token for English)."""
    return len(text) // 4


def _format_evidence_batch(evidence_batch: List[Evidence]) -> str:
    """Format a batch of evidence for the prompt."""
    lines = []
    for e in evidence_batch:
        verdict = "SUPPORTED" if e.supports_claim else "NOT SUPPORTED"
        lines.append(
            f"- Claim: {e.claim}\n"
            f"  Verdict: {verdict} (confidence {e.confidence:.2f})\n"
            f"  Source: {e.source}\n"
            f"  Quote: {e.quote!r}"
        )
    return "\n".join(lines) if lines else "(no evidence gathered)"


def _should_chunk(evidence: List[Evidence]) -> bool:
    """Determine if we need to chunk based on token estimation."""
    formatted = _format_evidence_batch(evidence)
    estimated_tokens = _estimate_tokens(formatted)
    return estimated_tokens > MAX_TOKENS_ESTIMATE or len(evidence) > CHUNK_SIZE


def _generate_chunk(
    query: str,
    evidence_batch: List[Evidence],
    chunk_num: int,
    total_chunks: int,
    router: ModelRouter,
    revision_notes: str = None,
    subtask_info: str = "",
) -> Dict[str, Any]:
    """
    Generate a report section for a chunk of evidence.
    This function is designed to run in a thread pool.
    """
    # Get thread-specific router
    thread_router = _get_thread_router(router)
    
    evidence_block = _format_evidence_batch(evidence_batch)
    supported_count = sum(1 for e in evidence_batch if e.supports_claim)
    
    # Determine section topic from evidence
    topics = set()
    for e in evidence_batch:
        # Try to extract topic from claim or evidence
        claim_words = e.claim.split()[:5]
        if claim_words:
            topics.add(" ".join(claim_words[:3]))
    
    topic_heading = f"## Section {chunk_num}"
    if topics:
        # Use the most common topic or first one
        topic = list(topics)[0].title()
        topic_heading = f"## {topic}"

    user_content = (
        f"Query: {query}\n\n"
        f"Chunk {chunk_num} of {total_chunks}\n"
        f"Section heading to use: {topic_heading}\n"
        f"Supported claims in this chunk: {supported_count}\n\n"
        f"Evidence for this section:\n{evidence_block}"
    )
    if subtask_info:
        user_content += f"\n\nSubtask context: {subtask_info}"
    if revision_notes:
        user_content += f"\n\nRevision notes:\n{revision_notes}"

    try:
        response = thread_router.invoke(
            [
                SystemMessage(content=CHUNK_SYSTEM_PROMPT),
                HumanMessage(content=user_content),
            ]
        )
        draft = response.content
        
        # Ensure the chunk has a proper heading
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
        logger.error(f"Chunk {chunk_num} generation failed: {e}")
        return {
            "success": False,
            "chunk_num": chunk_num,
            "content": f"{topic_heading}\n\nError generating this section: {str(e)}",
            "evidence_count": len(evidence_batch),
            "error": str(e),
        }


def _group_evidence_by_subtask(evidence: List[Evidence], state: ResearchState) -> Dict[str, List[Evidence]]:
    """Group evidence by subtask for better organization."""
    grouped = {}
    
    # Build claim_id -> subtask_id mapping
    claim_to_subtask = {}
    for claim in state.get("claims", []):
        claim_to_subtask[claim.id] = claim.subtask_id
    
    for e in evidence:
        subtask_id = claim_to_subtask.get(e.claim_id, "unknown")
        grouped.setdefault(subtask_id, []).append(e)
    
    return grouped


def _create_balanced_chunks(evidence: List[Evidence], max_chunk_size: int = CHUNK_SIZE) -> List[List[Evidence]]:
    """Create balanced chunks from evidence."""
    chunks = []
    current_chunk = []
    current_size = 0
    
    for e in evidence:
        # Estimate size of this evidence item (chars)
        size = len(e.claim) + len(e.quote)
        
        # If adding this evidence would exceed chunk size, start new chunk
        if current_size + size > max_chunk_size * 100 and current_chunk:
            chunks.append(current_chunk)
            current_chunk = []
            current_size = 0
        
        current_chunk.append(e)
        current_size += size
    
    if current_chunk:
        chunks.append(current_chunk)
    
    return chunks


def _generate_parallel_chunks(
    query: str,
    chunks: List[List[Evidence]],
    router: ModelRouter,
    revision_notes: str = None,
    max_workers: int = MAX_WORKERS,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Generate all chunks in parallel using ThreadPoolExecutor.
    Returns (successful_results, failed_results).
    """
    successful = []
    failed = []
    total_chunks = len(chunks)
    
    logger.info(f"Generating {total_chunks} chunks in parallel with {max_workers} workers")
    
    # Use ThreadPoolExecutor for parallel execution
    with ThreadPoolExecutor(max_workers=min(max_workers, total_chunks)) as executor:
        # Submit all chunk generation tasks
        future_to_chunk = {
            executor.submit(
                _generate_chunk,
                query,
                chunk,
                i + 1,
                total_chunks,
                router,
                revision_notes,
                f"Subtask group {i+1}",  # Optional subtask info
            ): i
            for i, chunk in enumerate(chunks)
        }
        
        # Collect results as they complete
        for future in as_completed(future_to_chunk):
            chunk_index = future_to_chunk[future]
            try:
                result = future.result(timeout=CHUNK_TIMEOUT)
                if result["success"]:
                    successful.append(result)
                    logger.info(f"Chunk {result['chunk_num']} completed successfully")
                else:
                    failed.append(result)
                    logger.warning(f"Chunk {result['chunk_num']} failed: {result.get('error', 'Unknown error')}")
            except Exception as e:
                logger.error(f"Chunk {chunk_index + 1} timed out or crashed: {e}")
                failed.append({
                    "success": False,
                    "chunk_num": chunk_index + 1,
                    "content": f"## Section {chunk_index + 1}\n\nError: {str(e)}",
                    "error": str(e),
                })
    
    # Sort chunks by number for consistent ordering
    successful.sort(key=lambda x: x["chunk_num"])
    failed.sort(key=lambda x: x["chunk_num"])
    
    logger.info(f"Completed: {len(successful)} successful, {len(failed)} failed chunks")
    return successful, failed


def _synthesize_report(
    query: str,
    successful_chunks: List[Dict[str, Any]],
    failed_chunks: List[Dict[str, Any]],
    all_evidence: List[Evidence],
    router: ModelRouter,
    revision_notes: str = None,
) -> str:
    """Synthesize all chunks into final report."""
    # Combine successful chunks
    combined_sections = "\n\n".join(
        chunk["content"]
        for chunk in successful_chunks
    )
    
    # Add failed chunks as warnings
    if failed_chunks:
        error_sections = "\n\n".join(
            chunk["content"]
            for chunk in failed_chunks
        )
        combined_sections += f"\n\n## Generation Errors\n\nThe following sections encountered errors:\n\n{error_sections}"

    evidence_summary = _format_evidence_batch(all_evidence)
    supported_count = sum(1 for e in all_evidence if e.supports_claim)

    user_content = (
        f"Query: {query}\n\n"
        f"Total supported claims: {supported_count}\n\n"
        f"Section drafts to synthesize:\n{combined_sections}\n\n"
        f"Full evidence list for reference:\n{evidence_summary}"
    )
    if revision_notes:
        user_content += f"\n\nRevision notes:\n{revision_notes}"

    try:
        response = router.invoke(
            [
                SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
                HumanMessage(content=user_content),
            ]
        )
        return response.content
    except Exception as e:
        logger.error(f"Synthesis failed: {e}")
        # Fallback: just join chunks with a header
        return f"# Research Report\n\n{combined_sections}"


def _generate_single_report(state: ResearchState, router: ModelRouter) -> dict:
    """Original single-call report generation for small evidence sets."""
    evidence_block = _format_evidence_batch(state.get("evidence", []))
    revision_notes = state.get("revision_notes")
    supported_count = sum(1 for e in state.get("evidence", []) if e.supports_claim)

    user_content = (
        f"Query: {state['query']}\n\n"
        f"Supported claim count: {supported_count} "
        f"(use this to judge how thorough the report should be — "
        f"see LENGTH AND STRUCTURE in your instructions)\n\n"
        f"Evidence:\n{evidence_block}"
    )
    if revision_notes:
        user_content += f"\n\nRevision notes from human reviewer:\n{revision_notes}"

    try:
        response = router.invoke(
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_content)]
        )
        draft = response.content
    except Exception as e:
        logger.error("Report generation failed: %s", e)
        draft = f"Report generation failed: {e}"

    return {"report_draft": draft, "model_used": router.last_model_used}


def report_generator_node(state: ResearchState, router: ModelRouter) -> dict:
    """
    Main entry point for report generation.
    Automatically chunks evidence and processes in parallel if needed.
    """
    evidence = state.get("evidence", [])
    query = state["query"]
    revision_notes = state.get("revision_notes")
    
    # If no evidence, return early
    if not evidence:
        return {
            "report_draft": "# Research Report\n\nNo evidence was gathered for this query.",
            "model_used": router.last_model_used
        }
    
    # Check if we need chunking
    if not _should_chunk(evidence):
        logger.info(f"Generating single report with {len(evidence)} evidence items")
        return _generate_single_report(state, router)
    
    logger.info(f"Chunking report generation: {len(evidence)} evidence items")
    
    # Group evidence by subtask for better organization
    grouped_evidence = _group_evidence_by_subtask(evidence, state)
    
    # Create balanced chunks from grouped evidence
    all_chunks = []
    for subtask_id, ev_list in grouped_evidence.items():
        subtask_chunks = _create_balanced_chunks(ev_list)
        all_chunks.extend(subtask_chunks)
    
    # If chunks are too few, just use single report
    if len(all_chunks) <= 1:
        logger.info("Only one chunk needed, using single report generation")
        return _generate_single_report(state, router)
    
    logger.info(f"Split evidence into {len(all_chunks)} chunks for parallel processing")
    
    # Generate chunks in parallel
    successful, failed = _generate_parallel_chunks(
        query=query,
        chunks=all_chunks,
        router=router,
        revision_notes=revision_notes,
        max_workers=min(MAX_WORKERS, len(all_chunks)),
    )
    
    # If all chunks failed, fall back to single report
    if not successful:
        logger.warning("All chunks failed, falling back to single report generation")
        return _generate_single_report(state, router)
    
    # If only one chunk succeeded, use it directly
    if len(successful) == 1:
        logger.info("Only one chunk succeeded, using it directly")
        draft = successful[0]["content"]
        # Add title and summary if missing
        if not draft.strip().startswith("#"):
            draft = f"# Research Report\n\n{draft}"
        return {"report_draft": draft, "model_used": router.last_model_used}
    
    # Synthesize final report from all chunks
    logger.info(f"Synthesizing {len(successful)} successful chunks into final report")
    final_report = _synthesize_report(
        query=query,
        successful_chunks=successful,
        failed_chunks=failed,
        all_evidence=evidence,
        router=router,
        revision_notes=revision_notes,
    )
    
    return {"report_draft": final_report, "model_used": router.last_model_used}