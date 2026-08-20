"""
Evidence/Claim Verification — the differentiator described in the roadmap.
Two steps, run in sequence inside this one graph node:

1. Extract claims from research_results + retrieved_docs (structured output)
2. For each claim, verify it against the best-matching source passage:
   classify SUPPORTED / CONTRADICTED / INSUFFICIENT with a confidence score,
   producing an Evidence object (claim, source, quote, confidence, supports_claim)

Claims whose best evidence has confidence below LOW_CONFIDENCE_THRESHOLD are
collected into low_confidence_claim_ids — graph.py routes on that list to
decide whether to loop back to research or proceed to reporting.

PERFORMANCE PATCH (speed pass):
Previously this made ONE LLM call PER CLAIM for verification — with
MAX_CLAIMS=25, that's up to 25 sequential round-trips through
ModelRouter's groq->gemini->openai fallback chain, each individually
throttled. That was the single largest contributor to multi-minute run
times. Two changes:

1. BATCHED verification: all claims belonging to one subtask are now
   verified in a SINGLE structured-output call (list in, list out,
   matched by claim_id) instead of one call per claim. This turns
   O(claims) LLM calls into O(subtasks) — e.g. 25 calls -> ~5-8 calls
   for a typical plan.
2. CONCURRENT subtasks: extraction and verification across different
   subtasks are independent of each other, so both now run in a
   ThreadPoolExecutor instead of a plain sequential for-loop. LLM calls
   are I/O-bound (waiting on an HTTP response), so threads give real
   wall-clock parallelism here despite the GIL.

Correctness safety net: if a batch verification call returns a
malformed/mismatched result (wrong count, missing claim_ids — structured
output enforcement varies across the 3 fallback providers), this falls
back to the original one-call-per-claim path for just that subtask's
claims, rather than silently dropping or mis-assigning verdicts.
"""
import logging
import uuid
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from app.agent.model_router import ModelRouter
from app.agent.schemas import Claim, Evidence
from app.agent.state import ResearchState

logger = logging.getLogger("agent.nodes.evidence_verifier")

LOW_CONFIDENCE_THRESHOLD = 0.6
MAX_CLAIMS = 25
MAX_WORKERS = 5  # concurrent subtask threads for extraction/verification
CLAIM_EXTRACTION_TIMEOUT = 30  # 30 seconds for extraction
VERIFICATION_TIMEOUT = 45  # 45 seconds for verification

EXTRACT_SYSTEM_PROMPT = """You are a research claim extraction system.

Extract factual, independently verifiable claims from the provided source
excerpts.

Rules:
1. Use ONLY information explicitly present in the source excerpts.
2. Do NOT use your own knowledge.
3. Do NOT infer facts that are not stated in the excerpts.
4. Each claim must be one specific, self-contained factual statement.
5. Do not combine multiple facts into one claim.
6. Do not return opinions, recommendations, questions, or vague statements.
7. Claims must be specific enough to verify against a source passage.
8. Deduplicate claims that express the same fact.
9. Prefer claims directly relevant to the research query.
10. If the excerpts contain usable factual information, extract the claims.
11. Return an empty list only when there is genuinely no usable factual
    information.

Return only the structured claim list.
"""

VERIFY_SYSTEM_PROMPT = """You are a strict fact-verifier. Given a CLAIM and a
SOURCE PASSAGE, determine whether the passage supports, contradicts, or gives
insufficient information about the claim. Quote the exact relevant span from
the passage (verbatim, as short as possible). Give a confidence score from
0.0 to 1.0 reflecting how directly and unambiguously the passage settles the
claim — not how important the claim is."""

VERIFY_BATCH_SYSTEM_PROMPT = """You are a strict fact-verifier. You will be
given a list of (claim, source passage) pairs, each with a claim_id. For
EVERY item in the list, determine whether its passage supports, contradicts,
or gives insufficient information about its claim. Quote the exact relevant
span from the passage (verbatim, as short as possible) for each. Give a
confidence score from 0.0 to 1.0 reflecting how directly and unambiguously
the passage settles the claim.

You MUST return exactly one result per input claim_id, echoing the same
claim_id back in your output so results can be matched to inputs. Do not
skip, merge, or add items."""


class _ClaimList(BaseModel):
    claims: list[str]


class _VerificationResult(BaseModel):
    verdict: Literal["SUPPORTED", "CONTRADICTED", "INSUFFICIENT"]
    quote: str
    confidence: float


class _BatchVerificationItem(BaseModel):
    claim_id: str
    verdict: Literal["SUPPORTED", "CONTRADICTED", "INSUFFICIENT"]
    quote: str
    confidence: float


class _BatchVerificationResult(BaseModel):
    results: list[_BatchVerificationItem]


def _excerpts_for_subtask(subtask_id: str, findings: list, docs: list) -> str:
    return "\n\n".join(
        [f"[web:{f.source}] {f.content[:1500]}" for f in findings if f.subtask_id == subtask_id]
        + [f"[kb:{d.source_path}] {d.content[:1500]}" for d in docs if d.subtask_id == subtask_id]
    )


def _extract_claims_for_subtask(
    subtask, excerpts: str, query: str, router: ModelRouter
) -> list[Claim]:
    if not excerpts:
        return []

    logger.debug("Claim extraction input for subtask %s:\n%s", subtask.id, excerpts[:2000])

    structured = router.with_structured_output(_ClaimList)
    try:
        result: _ClaimList = structured.invoke(
            [
                SystemMessage(content=EXTRACT_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Query: {query}\nSub-task: {subtask.description}\n\n"
                        f"Source excerpts:\n{excerpts}"
                    )
                ),
            ]
        )
    except Exception as e:  # noqa: BLE001
        logger.error("Claim extraction failed for subtask %s: %s", subtask.id, e)
        return []

    return [
        Claim(id=str(uuid.uuid4()), subtask_id=subtask.id, text=text)
        for text in result.claims
    ]


def _extract_claims(state: ResearchState, router: ModelRouter) -> list[Claim]:
    """Extraction across subtasks with timeout handling."""
    findings = state.get("research_results", [])
    docs = state.get("retrieved_docs", [])
    plan = state.get("plan", [])
    logger.info(
        "Evidence verifier received %d web findings and %d KB documents",
        len(findings),
        len(docs),
    )

    if not findings and not docs:
        return []

    subtasks_with_excerpts = []
    for subtask in plan:
        excerpts = _excerpts_for_subtask(subtask.id, findings, docs)
        if not excerpts:
            logger.debug("No evidence gathered for subtask %s — skipping extraction", subtask.id)
            continue
        subtasks_with_excerpts.append((subtask, excerpts))

    if not subtasks_with_excerpts:
        return []

    claims: list[Claim] = []
    total_subtasks = len(subtasks_with_excerpts)
    workers = min(MAX_WORKERS, total_subtasks)
    
    logger.info(f"Extracting claims from {total_subtasks} subtasks with {workers} workers (timeout: {CLAIM_EXTRACTION_TIMEOUT}s)")
    
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_extract_claims_for_subtask, subtask, excerpts, state["query"], router): subtask.id
            for subtask, excerpts in subtasks_with_excerpts
        }
        
        completed = 0
        start_time = time.time()
        
        try:
            for future in as_completed(futures, timeout=CLAIM_EXTRACTION_TIMEOUT):
                subtask_id = futures[future]
                try:
                    result = future.result()
                    if result:
                        claims.extend(result)
                        logger.info(f"Subtask {subtask_id}: extracted {len(result)} claims")
                    completed += 1
                except Exception as e:
                    logger.error("Claim extraction thread failed for subtask %s: %s", subtask_id, e)
                    
        except TimeoutError:
            elapsed = time.time() - start_time
            pending = {futures[future]: future for future in futures if not future.done()}
            logger.warning(
                f"Claim extraction timed out after {elapsed:.1f}s. "
                f"{len(pending)} of {total_subtasks} subtasks still pending: {list(pending.keys())}"
            )
            # Cancel pending futures
            for future in pending.values():
                future.cancel()
            
            if not claims:
                logger.error("No claims extracted before timeout - this may indicate slow API responses")
                # Return empty list to avoid further errors
                return []

    claims = claims[:MAX_CLAIMS]
    logger.info("Extracted %d claims from %d subtasks", len(claims), completed)
    return claims


def _best_source_for_claim(claim: Claim, state: ResearchState) -> tuple[str, str]:
    """Unchanged from the original — restricts candidates to the claim's
    own subtask, falls back to pooling all subtasks if none found."""
    findings = state.get("research_results", [])
    docs = state.get("retrieved_docs", [])
    candidates = [
        (f.source, f.content) for f in findings if f.subtask_id == claim.subtask_id
    ] + [
        (d.source_path, d.content) for d in docs if d.subtask_id == claim.subtask_id
    ]
    if not candidates:
        logger.warning(
            "No findings/docs found for claim %s's subtask_id=%r — falling back to searching all subtasks",
            claim.id,
            claim.subtask_id,
        )
        candidates = [(f.source, f.content) for f in findings] + [(d.source_path, d.content) for d in docs]
    if not candidates:
        return "", ""
    claim_tokens = set(claim.text.lower().split())
    best = max(candidates, key=lambda c: len(claim_tokens & set(c[1].lower().split())))
    return best


def _verify_claim_single(claim: Claim, source: str, passage: str, router: ModelRouter) -> Evidence:
    """The original per-claim verification path. Kept as-is and used both
    for claims with no passage AND as the fallback if batch verification
    for a subtask fails/mismatches."""
    if not passage:
        return Evidence(
            claim_id=claim.id, claim=claim.text, source="", quote="", confidence=0.0, supports_claim=False
        )

    structured = router.with_structured_output(_VerificationResult)
    try:
        result: _VerificationResult = structured.invoke(
            [
                SystemMessage(content=VERIFY_SYSTEM_PROMPT),
                HumanMessage(content=f"CLAIM: {claim.text}\n\nSOURCE PASSAGE:\n{passage[:3000]}"),
            ]
        )
    except Exception as e:  # noqa: BLE001
        logger.error("Verification failed for claim %s: %s", claim.id, e)
        return Evidence(
            claim_id=claim.id, claim=claim.text, source=source, quote="", confidence=0.0, supports_claim=False
        )

    verdict_normalized = result.verdict.strip().upper()
    if verdict_normalized not in ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT"):
        logger.warning(
            "Unexpected verdict value %r for claim %s — treating as unsupported",
            result.verdict,
            claim.id,
        )

    return Evidence(
        claim_id=claim.id,
        claim=claim.text,
        source=source,
        quote=result.quote,
        confidence=result.confidence,
        supports_claim=verdict_normalized == "SUPPORTED",
    )


def _verify_claims_for_subtask(claims: list[Claim], state: ResearchState, router: ModelRouter) -> list[Evidence]:
    """Verify every claim belonging to one subtask in a SINGLE structured
    output call, instead of one call per claim. Falls back to per-claim
    verification for this subtask if the batch call fails outright or
    returns a mismatched claim_id set (structured-output enforcement
    quality varies across the groq/gemini/openai fallback chain, so this
    can't assume a well-formed 1:1 response)."""
    # Resolve each claim's best passage up front (cheap, no LLM call).
    resolved = [(claim, *_best_source_for_claim(claim, state)) for claim in claims]

    with_passage = [(c, s, p) for c, s, p in resolved if p]
    without_passage = [(c, s, p) for c, s, p in resolved if not p]

    evidence: list[Evidence] = [
        Evidence(claim_id=c.id, claim=c.text, source="", quote="", confidence=0.0, supports_claim=False)
        for c, s, p in without_passage
    ]

    if not with_passage:
        return evidence

    batch_input_lines = []
    for claim, source, passage in with_passage:
        batch_input_lines.append(
            f"claim_id: {claim.id}\nCLAIM: {claim.text}\nSOURCE PASSAGE:\n{passage[:3000]}\n---"
        )
    batch_content = "\n".join(batch_input_lines)

    structured = router.with_structured_output(_BatchVerificationResult)
    try:
        result: _BatchVerificationResult = structured.invoke(
            [
                SystemMessage(content=VERIFY_BATCH_SYSTEM_PROMPT),
                HumanMessage(content=batch_content),
            ]
        )
        by_claim_id = {item.claim_id: item for item in result.results}
        expected_ids = {c.id for c, s, p in with_passage}

        if set(by_claim_id.keys()) != expected_ids:
            raise ValueError(
                f"batch verification returned mismatched claim_ids "
                f"(expected {len(expected_ids)}, got {len(by_claim_id)})"
            )

        for claim, source, passage in with_passage:
            item = by_claim_id[claim.id]
            verdict_normalized = item.verdict.strip().upper()
            evidence.append(
                Evidence(
                    claim_id=claim.id,
                    claim=claim.text,
                    source=source,
                    quote=item.quote,
                    confidence=item.confidence,
                    supports_claim=verdict_normalized == "SUPPORTED",
                )
            )
        return evidence

    except Exception as e:  # noqa: BLE001
        logger.warning(
            "Batch verification failed/mismatched for %d claims (%s) — falling back to per-claim verification",
            len(with_passage),
            e,
        )
        for claim, source, passage in with_passage:
            evidence.append(_verify_claim_single(claim, source, passage, router))
        return evidence


def evidence_verifier_node(state: ResearchState, router: ModelRouter) -> dict:
    claims = _extract_claims(state, router)

    # Group claims by subtask so each subtask's claims are verified
    # together in one batch call, and different subtasks' batches run
    # concurrently.
    claims_by_subtask: dict[str, list[Claim]] = {}
    for claim in claims:
        claims_by_subtask.setdefault(claim.subtask_id, []).append(claim)

    evidence: list[Evidence] = []
    if claims_by_subtask:
        total_subtasks = len(claims_by_subtask)
        workers = min(MAX_WORKERS, total_subtasks)
        logger.info(f"Verifying claims from {total_subtasks} subtasks with {workers} workers (timeout: {VERIFICATION_TIMEOUT}s)")
        
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_verify_claims_for_subtask, subtask_claims, state, router): subtask_id
                for subtask_id, subtask_claims in claims_by_subtask.items()
            }
            
            completed = 0
            start_time = time.time()
            
            try:
                for future in as_completed(futures, timeout=VERIFICATION_TIMEOUT):
                    subtask_id = futures[future]
                    try:
                        result = future.result()
                        if result:
                            evidence.extend(result)
                            logger.info(f"Subtask {subtask_id}: verified {len(result)} claims")
                        completed += 1
                    except Exception as e:
                        logger.error("Verification thread failed for subtask %s: %s", subtask_id, e)
                        
            except TimeoutError:
                elapsed = time.time() - start_time
                pending = {futures[future]: future for future in futures if not future.done()}
                logger.warning(
                    f"Verification timed out after {elapsed:.1f}s. "
                    f"{len(pending)} of {total_subtasks} subtasks still pending: {list(pending.keys())}"
                )
                # Cancel pending futures
                for future in pending.values():
                    future.cancel()
                
                if not evidence:
                    logger.error("No evidence verified before timeout - this may indicate slow API responses")
                    # Return empty evidence list

    low_confidence_ids = [e.claim_id for e in evidence if e.confidence < LOW_CONFIDENCE_THRESHOLD]
    pass_number = state.get("verification_pass", 0) + 1

    logger.info(
        "Verification pass %d: %d claims, %d low-confidence, %d verified",
        pass_number,
        len(claims),
        len(low_confidence_ids),
        len(evidence),
    )

    return {
        "claims": claims,
        "evidence": evidence,
        "low_confidence_claim_ids": low_confidence_ids,
        "verification_pass": pass_number,
        "model_used": router.last_model_used,
    }