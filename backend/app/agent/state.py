"""
Graph state. research_results / retrieved_docs / claims / evidence / errors
use `operator.add` reducers so that parallel branches (web researcher +
knowledge retriever fan-out) merge instead of overwrite each other when
LangGraph combines concurrent node outputs.

Every node function returns a PARTIAL dict matching a subset of these keys —
never mutate state in place, never return the full state back.
"""
import operator
from typing import Annotated, Literal, TypedDict

from app.agent.schemas import Claim, Evidence, RawFinding, RetrievedDoc, SubTask


class ResearchState(TypedDict, total=False):
    # input
    query: str
    job_id: str

    # planning
    plan: list[SubTask]

    # research (parallel branches merge via operator.add)
    research_results: Annotated[list[RawFinding], operator.add]
    retrieved_docs: Annotated[list[RetrievedDoc], operator.add]

    # verification
    claims: Annotated[list[Claim], operator.add]
    evidence: Annotated[list[Evidence], operator.add]
    low_confidence_claim_ids: list[str]
    verification_pass: int

    # reporting
    report_draft: str | None

    # human-in-the-loop (wired up in Phase 5 — fields reserved now so state
    # shape doesn't change later)
    human_decision: Literal["approved", "revise", "rejected"] | None
    revision_notes: str | None
    final_report: str | None

    # observability
    model_used: str | None
    errors: Annotated[list[str], operator.add]
    # Per-node wall-clock duration in ms, keyed by node name — populated by
    # graph.py's _with_timing() wrapper, not inferred from stream-chunk gaps
    # (which, for the fan-out step, used to report the max of two concurrent
    # nodes as if it were either one's individual duration). See
    # api/routes.py for the consumer side.
    node_durations: Annotated[dict[str, float], operator.or_]