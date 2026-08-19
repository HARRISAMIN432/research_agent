"""
Manual smoke test — not pytest, just a way to eyeball a full run through
report generation. Uses an in-memory checkpointer since this script doesn't
demonstrate the resume-after-interrupt flow — see agent/run_review.py for
that (it needs the real Postgres checkpointer to be worth anything, since
the whole point of Phase 5 is surviving a process restart mid-review).

Run: python -m agent.smoke_test "your research query"

Requires: docker compose db running, rag.ingest already run at least once,
OPENAI_API_KEY / GOOGLE_API_KEY set, and (optionally) TAVILY_API_KEY for
better web search — falls back to DuckDuckGo without it.
"""
import logging
import sys
import uuid

from langgraph.checkpoint.memory import MemorySaver

from app.agent.graph import build_graph

logging.basicConfig(level=logging.INFO)


def main() -> None:
    query = " ".join(sys.argv[1:]) or "Is PostgreSQL + pgvector sufficient for a production RAG system?"
    graph = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = graph.invoke({"query": query, "verification_pass": 0}, config=config)

    print("\n=== PLAN ===")
    for t in result.get("plan", []):
        print(f"  [{t.kind}] {t.description}")

    print(f"\n=== EVIDENCE ({len(result.get('evidence', []))} items) ===")
    for e in result.get("evidence", []):
        print(f"  [{'OK' if e.supports_claim else 'NO'} {e.confidence:.2f}] {e.claim}")

    if "__interrupt__" in result:
        print("\n=== PAUSED FOR HUMAN REVIEW ===")
        print(result["__interrupt__"][0].value["report_draft"])
        print("\n(this script doesn't resume it — use agent/run_review.py for that)")
    else:
        print("\n=== REPORT DRAFT ===")
        print(result.get("report_draft", "(none)"))


if __name__ == "__main__":
    main()
