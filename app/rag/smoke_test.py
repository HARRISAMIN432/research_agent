"""
Manual sanity check for Phase 1. Not a real pytest suite (that comes in
Phase 8/evals) — just prints results so you can eyeball retrieval quality
after `python -m rag.ingest`.

Run: python -m rag.smoke_test "your query here"
"""
import sys

from app.rag.retriever import retrieve


def main() -> None:
    query = " ".join(sys.argv[1:]) or "What is pgvector?"
    results = retrieve(query)
    print(f"Query: {query!r}\n")
    if not results:
        print("No results — did you run `python -m rag.ingest` first?")
        return
    for r in results:
        print(f"[{r.distance:.4f}] {r.source_path} (chunk)")
        print(f"    {r.content[:200]!r}")
        print()


if __name__ == "__main__":
    main()
