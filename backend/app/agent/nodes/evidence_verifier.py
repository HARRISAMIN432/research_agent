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
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from app.agent.model_router import ModelRouter
from app.agent.schemas import Claim, Evidence
from app.agent.state import ResearchState

logger = logging.getLogger("agent.nodes.evidence_verifier")

LOW_CONFIDENCE_THRESHOLD = 0.6
MAX_CLAIMS = 25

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


class _ClaimList(BaseModel):
    claims: list[str]


class _VerificationResult(BaseModel):
    # Was a plain `str` — with_structured_output only enforces that this
    # field exists, not its value, so the model was free to return
    # "Supported", "SUPPORTED.", etc. and the exact-match check below
    # (`verdict == "SUPPORTED"`) silently treated every variant as False.
    # That's how every claim in a run came back supports_claim=False even
    # at confidence 1.00. Literal forces the structured-output schema to
    # only accept these three exact values.
    verdict: Literal["SUPPORTED", "CONTRADICTED", "INSUFFICIENT"]
    quote: str
    confidence: float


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

    # Debug: log what's actually being sent to the extractor. This is what
    # you want to inspect first if extraction ever returns 0 claims again —
    # it tells you immediately whether the problem is "no usable evidence
    # reached the model" (bad research upstream) vs. an actual extraction
    # failure. Truncated to keep logs readable; raise/remove the slice if you
    # need the full text while debugging.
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

    claims: list[Claim] = []
    for subtask in plan:
        excerpts = _excerpts_for_subtask(subtask.id, findings, docs)
        if not excerpts:
            logger.debug("No evidence gathered for subtask %s — skipping extraction", subtask.id)
            continue
        subtask_claims = _extract_claims_for_subtask(subtask, excerpts, state["query"], router)
        claims.extend(subtask_claims)
        if len(claims) >= MAX_CLAIMS:
            break

    claims = claims[:MAX_CLAIMS]
    logger.info("Extracted %d claims", len(claims))
    return claims


def _best_source_for_claim(claim: Claim, state: ResearchState) -> tuple[str, str]:
    """Source selection: restrict candidates to findings/docs from the SAME
    subtask the claim was extracted from (claim.subtask_id), then pick by
    token overlap within that subtask.

    Previously this pooled every finding/doc from every subtask in the whole
    state as candidates, ignoring claim.subtask_id entirely. That let a claim
    from one subtask (e.g. "the MCU launched in 2008 with Iron Man", from the
    MCU subtask) get matched against an unrelated passage from a different
    subtask (e.g. the comics reading-order guide) if that passage happened to
    share more generic overlapping words ("Marvel", "comics"). The claim was
    true, but the verifier was correctly reporting that the WRONG passage
    didn't support it — which is how confidently-true claims kept coming back
    NOT SUPPORTED at confidence 1.00 even after the verdict-parsing bug was
    fixed. Restricting candidates to the claim's own subtask keeps the
    verifier looking at the passage the claim actually came from."""
    findings = state.get("research_results", [])
    docs = state.get("retrieved_docs", [])
    candidates = [
        (f.source, f.content) for f in findings if f.subtask_id == claim.subtask_id
    ] + [
        (d.source_path, d.content) for d in docs if d.subtask_id == claim.subtask_id
    ]
    if not candidates:
        # Fallback: claim.subtask_id didn't match anything (shouldn't happen
        # given how claims are extracted, but don't silently return no
        # evidence if it does — fall back to the old pooled-search behavior
        # rather than failing the claim outright).
        logger.warning(
            "No findings/docs found for claim %s's subtask_id=%r — falling back to searching all subtasks",
            claim.id,
            claim.subtask_id,
        )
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

    # Defense-in-depth: Literal on _VerificationResult should already
    # guarantee this, but normalize (strip/upper) rather than trust exact
    # string equality across three provider fallbacks (groq/gemini/openai),
    # since structured-output enforcement quality varies by provider.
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