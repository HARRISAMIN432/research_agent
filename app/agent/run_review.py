"""
Worked example of the two-part interaction human_review_node requires:
start a job (runs until it hits interrupt()), then separately resume it with
a decision. In the real API (Phase 7) these become two endpoints:
POST /research (start) and POST /research/{job_id}/review (resume). This
file exists so you can exercise both halves manually before the API exists.

Run:
    python -m agent.run_review start "your query"
    python -m agent.run_review resume <thread_id> approved
    python -m agent.run_review resume <thread_id> revise "add more on X"
    python -m agent.run_review resume <thread_id> rejected
"""
import logging
import sys
import uuid

from langgraph.types import Command

from app.agent.checkpointer import get_checkpointer
from app.agent.graph import build_graph

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("agent.run_review")


def start(query: str) -> None:
    thread_id = str(uuid.uuid4())
    with get_checkpointer() as checkpointer:
        graph = build_graph(checkpointer=checkpointer)
        config = {"configurable": {"thread_id": thread_id}}
        result = graph.invoke({"query": query, "verification_pass": 0}, config=config)

        if "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            print(f"\nthread_id: {thread_id}  (save this to resume)\n")
            print(f"Report draft:\n{payload['report_draft']}\n")
            print(f"{payload['total_claims']} claims, {len(payload['low_confidence_claims'])} low-confidence")
            print("\nWaiting for review — run:")
            print(f'  python -m agent.run_review resume {thread_id} approved')
        else:
            # graph completed without hitting the interrupt (e.g. no evidence at all)
            print("\nGraph completed without reaching human review:")
            print(result.get("report_draft", "(no report)"))


def resume(thread_id: str, action: str, notes: str | None = None) -> None:
    if action not in ("approved", "revise", "rejected"):
        raise ValueError("action must be one of: approved, revise, rejected")

    with get_checkpointer() as checkpointer:
        graph = build_graph(checkpointer=checkpointer)
        config = {"configurable": {"thread_id": thread_id}}
        result = graph.invoke(Command(resume={"action": action, "notes": notes}), config=config)

        if "__interrupt__" in result:
            # revise loops back through report_generator straight into another interrupt
            payload = result["__interrupt__"][0].value
            print(f"\nRevised draft:\n{payload['report_draft']}\n")
            print(f"Waiting for review again — same thread_id: {thread_id}")
        elif result.get("final_report"):
            print("\n=== FINAL REPORT (approved) ===\n")
            print(result["final_report"])
        else:
            print(f"\nJob ended with decision: {result.get('human_decision')}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    command = sys.argv[1]
    if command == "start":
        start(" ".join(sys.argv[2:]))
    elif command == "resume":
        thread = sys.argv[2]
        decision = sys.argv[3]
        note_text = " ".join(sys.argv[4:]) or None
        resume(thread, decision, note_text)
    else:
        print(__doc__)
        sys.exit(1)
