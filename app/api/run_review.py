import asyncio
import logging
import sys
import uuid

from langgraph.types import Command

from app.agent.checkpointer import get_async_checkpointer
from app.agent.graph import build_graph
from app.agent.mcp_client import get_research_mcp_tools

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("agent.run_review")


async def start(query: str) -> None:
    thread_id = str(uuid.uuid4())
    tools = await get_research_mcp_tools()
    async with get_async_checkpointer() as checkpointer:
        graph = build_graph(checkpointer=checkpointer, tools=tools)
        config = {"configurable": {"thread_id": thread_id}}
        result = await graph.ainvoke({"query": query, "verification_pass": 0}, config=config)

        if "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            print(f"\nthread_id: {thread_id}  (save this to resume)\n")
            print(f"Report draft:\n{payload['report_draft']}\n")
            print(f"{payload['total_claims']} claims, {len(payload['low_confidence_claims'])} low-confidence")
            print("\nWaiting for review — run:")
            print(f'  python -m agent.run_review resume {thread_id} approved')
        else:
            print("\nGraph completed without reaching human review:")
            print(result.get("report_draft", "(no report)"))


async def resume(thread_id: str, action: str, notes: str | None = None) -> None:
    if action not in ("approved", "revise", "rejected"):
        raise ValueError("action must be one of: approved, revise, rejected")

    tools = await get_research_mcp_tools()
    async with get_async_checkpointer() as checkpointer:
        graph = build_graph(checkpointer=checkpointer, tools=tools)
        config = {"configurable": {"thread_id": thread_id}}
        result = await graph.ainvoke(Command(resume={"action": action, "notes": notes}), config=config)

        if "__interrupt__" in result:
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
        asyncio.run(start(" ".join(sys.argv[2:])))
    elif command == "resume":
        thread = sys.argv[2]
        decision = sys.argv[3]
        note_text = " ".join(sys.argv[4:]) or None
        asyncio.run(resume(thread, decision, note_text))
    else:
        print(__doc__)
        sys.exit(1)