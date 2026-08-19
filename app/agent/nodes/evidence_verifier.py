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
"""
import logging
import uuid

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from app.agent.model_router import ModelRouter
from app.agent.schemas import Claim, Evidence
from app.agent.state import ResearchState

logger = logging.getLogger("agent.nodes.evidence_verifier")

LOW_CONFIDENCE_THRESHOLD = 0.6
MAX_CLAIMS = 25

EXTRACT_SYSTEM_PROMPT = """You extract factual, checkable claims from research
notes. Given a set of source excerpts, produce a list of distinct claims that
a report about the original query would want to state. Each claim must be a
single, self-contained factual sentence — no hedging, no compound claims.
Skip claims that are pure opinion or too vague to verify."""

VERIFY_SYSTEM_PROMPT = """You are a strict fact-verifier. Given a CLAIM and a
SOURCE PASSAGE, determine whether the passage supports, contradicts, or gives
insufficient information about the claim. Quote the exact relevant span from
the passage (verbatim, as short as possible). Give a confidence score from
0.0 to 1.0 reflecting how directly and unambiguously the passage settles the
claim — not how important the claim is."""


class _ClaimList(BaseModel):
    claims: list[str]


class _VerificationResult(BaseModel):
    verdict: str  # "SUPPORTED" | "CONTRADICTED" | "INSUFFICIENT"
    quote: str
    confidence: float


def _extract_claims(state: ResearchState, router: ModelRouter) -> list[Claim]:
    findings = state.get("research_results", [])
    docs = state.get("retrieved_docs", [])
    if not findings and not docs:
        return []

    excerpts = "\n\n".join(
        [f"[web:{f.source}] {f.content[:1500]}" for f in findings]
        + [f"[kb:{d.source_path}] {d.content[:1500]}" for d in docs]
    )

    structured = router.with_structured_output(_ClaimList)
    try:
        result: _ClaimList = structured.invoke(
            [
                SystemMessage(content=EXTRACT_SYSTEM_PROMPT),
                HumanMessage(content=f"Query: {state['query']}\n\nSource excerpts:\n{excerpts}"),
            ]
        )
    except Exception as e:  # noqa: BLE001
        logger.error("Claim extraction failed: %s", e)
        return []

    subtask_id = state["plan"][0].id if state.get("plan") else "t1"
    claims = [
        Claim(id=str(uuid.uuid4()), subtask_id=subtask_id, text=text)
        for text in result.claims[:MAX_CLAIMS]
    ]
    logger.info("Extracted %d claims", len(claims))
    return claims


def _best_source_for_claim(claim: Claim, state: ResearchState) -> tuple[str, str]:
    """Naive source selection for v1: use all findings/docs concatenated as
    context and let the verifier pick the relevant span itself, but track the
    single most likely source string for the Evidence record. Refine with a
    real per-claim retrieval pass if verification quality is too noisy."""
    findings = state.get("research_results", [])
    docs = state.get("retrieved_docs", [])
    candidates = [(f.source, f.content) for f in findings] + [(d.source_path, d.content) for d in docs]
    if not candidates:
        return "", ""
    # cheapest possible relevance heuristic: longest shared-token overlap.
    claim_tokens = set(claim.text.lower().split())
    best = max(candidates, key=lambda c: len(claim_tokens & set(c[1].lower().split())))
    return best


def _verify_claim(claim: Claim, state: ResearchState, router: ModelRouter) -> Evidence:
    source, passage = _best_source_for_claim(claim, state)
    if not passage:
        return Evidence(
            claim_id=claim.id,
            claim=claim.text,
            source="",
            quote="",
            confidence=0.0,
            supports_claim=False,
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

    return Evidence(
        claim_id=claim.id,
        claim=claim.text,
        source=source,
        quote=result.quote,
        confidence=result.confidence,
        supports_claim=result.verdict == "SUPPORTED",
    )


def evidence_verifier_node(state: ResearchState, router: ModelRouter) -> dict:
    claims = _extract_claims(state, router)
    evidence = [_verify_claim(c, state, router) for c in claims]

    low_confidence_ids = [e.claim_id for e in evidence if e.confidence < LOW_CONFIDENCE_THRESHOLD]
    pass_number = state.get("verification_pass", 0) + 1

    logger.info(
        "Verification pass %d: %d claims, %d low-confidence",
        pass_number,
        len(claims),
        len(low_confidence_ids),
    )

    return {
        "claims": claims,
        "evidence": evidence,
        "low_confidence_claim_ids": low_confidence_ids,
        "verification_pass": pass_number,
        "model_used": router.last_model_used,
    }
