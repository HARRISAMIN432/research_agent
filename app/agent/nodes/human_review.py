"""
Human review: pauses the graph via LangGraph's interrupt() and waits for an
external decision (approved / revise / rejected) before the report can
become final. Requires a checkpointer (see agent/checkpointer.py) — without
one, interrupt() has nothing to persist state to and the pause can't survive
a process restart.

Resuming: the caller resumes with `graph.invoke(Command(resume=decision), config)`
using the same thread_id config the graph was originally invoked with. See
agent/run_review.py for a worked example of both halves (start + resume).
"""
import logging

from langgraph.types import interrupt

from app.agent.state import ResearchState

logger = logging.getLogger("agent.nodes.human_review")


def _build_review_payload(state: ResearchState) -> dict:
    evidence = state.get("evidence", [])
    low_confidence = [e for e in evidence if e.confidence < 0.6]
    return {
        "report_draft": state.get("report_draft", ""),
        "total_sources": len({e.source for e in evidence if e.source}),
        "total_claims": len(evidence),
        "low_confidence_claims": [
            {"claim": e.claim, "confidence": e.confidence, "source": e.source} for e in low_confidence
        ],
    }


def human_review_node(state: ResearchState) -> dict:
    payload = _build_review_payload(state)
    logger.info(
        "Awaiting human review: %d claims, %d low-confidence",
        payload["total_claims"],
        len(payload["low_confidence_claims"]),
    )

    # Execution pauses here until the graph is resumed with a Command(resume=...)
    # carrying a dict like {"action": "approved" | "revise" | "rejected", "notes": str | None}
    decision = interrupt(payload)

    action = decision.get("action", "rejected")
    notes = decision.get("notes")

    update: dict = {"human_decision": action, "revision_notes": notes}
    if action == "approved":
        update["final_report"] = state.get("report_draft")

    return update
