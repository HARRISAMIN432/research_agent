import asyncio
import logging
import sys
import uuid

from langgraph.checkpoint.memory import MemorySaver

from app.agent.graph import build_graph

logging.basicConfig(level=logging.INFO)


async def main() -> None:
    query = " ".join(sys.argv[1:]) or "Is PostgreSQL + pgvector sufficient for a production RAG system?"
    # tools=None here on purpose: this script's whole point is a fast local
    # check without extra moving parts, so it keeps the old direct
    # rag/retriever.py fallback rather than spinning up the MCP server.
    graph = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = await graph.ainvoke({"query": query, "verification_pass": 0}, config=config)

    print("\n=== PLAN ===")
    for t in result.get("plan", []):
        print(f"  [{t.kind}] {t.description}")

    print(f"\n=== EVIDENCE ({len(result.get('evidence', []))} items) ===")
    for e in result.get("evidence", []):
        print(f"  [{'OK' if e.supports_claim else 'NO'} {e.confidence:.2f}] {e.claim}")

    if "__interrupt__" in result:
        print("\n=== PAUSED FOR HUMAN REVIEW ===")
        print(result["__interrupt__"][0].value["report_draft"])
        print("\n(this script doesn't resume it — use agent/run_review.py or the API for that)")
    else:
        print("\n=== REPORT DRAFT ===")
        print(result.get("report_draft", "(none)"))


if __name__ == "__main__":
    asyncio.run(main())