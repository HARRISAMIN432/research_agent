"""
Report generator: drafts a report from verified evidence only. Every
sentence that states a claim must be traceable to an Evidence object —
the prompt enforces inline citation-style references; low-confidence claims
are explicitly flagged rather than silently included.

Human review (Phase 5) sits after this node and can send state back here
with revision_notes — this node already accepts that field if present.
"""
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.model_router import ModelRouter
from app.agent.state import ResearchState

logger = logging.getLogger("agent.nodes.report_generator")

SYSTEM_PROMPT = """You write research reports strictly from verified evidence.
You will be given a query, a list of claims, and the evidence for each claim
(source, quote, confidence, supports_claim). Rules:
- Only state a claim if supports_claim is true. If a claim was contradicted
  or unsupported, either omit it or explicitly note the disagreement.
- Cite the source inline after each claim, e.g. "... (source: <source>)".
- Flag any claim with confidence below 0.6 with "[low confidence]".
- Write in clear prose with short sections, not a raw list of claims.
- If revision_notes are provided, address them directly in this draft."""


def _format_evidence(state: ResearchState) -> str:
    lines = []
    for e in state.get("evidence", []):
        verdict = "SUPPORTED" if e.supports_claim else "NOT SUPPORTED"
        lines.append(
            f"- Claim: {e.claim}\n"
            f"  Verdict: {verdict} (confidence {e.confidence:.2f})\n"
            f"  Source: {e.source}\n"
            f"  Quote: {e.quote!r}"
        )
    return "\n".join(lines) if lines else "(no evidence gathered)"


def report_generator_node(state: ResearchState, router: ModelRouter) -> dict:
    evidence_block = _format_evidence(state)
    revision_notes = state.get("revision_notes")

    user_content = f"Query: {state['query']}\n\nEvidence:\n{evidence_block}"
    if revision_notes:
        user_content += f"\n\nRevision notes from human reviewer:\n{revision_notes}"

    try:
        response = router.invoke(
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_content)]
        )
        draft = response.content
    except Exception as e:  # noqa: BLE001
        logger.error("Report generation failed: %s", e)
        draft = f"Report generation failed: {e}"

    return {"report_draft": draft, "model_used": router.last_model_used}
