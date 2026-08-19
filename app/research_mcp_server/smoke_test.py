"""
Exercises the Research MCP Server's tools directly (not through the agent),
per the roadmap's "test standalone before wiring into the agent" rule.

Requires: docker compose db running, rag.ingest already run.

Run: python -m research_mcp_server.smoke_test
"""
from app.research_mcp_server.schemas import GetSourceMetadataInput, SearchDocumentsInput
from app.research_mcp_server.tools.get_source_metadata import get_source_metadata
from app.research_mcp_server.tools.search_documents import search_documents


def main() -> None:
    print("=== search_documents ===")
    result = search_documents(SearchDocumentsInput(query="pgvector index types", top_k=3))
    if not result.results:
        print("No results — did you run `python -m rag.ingest` first?")
        return
    for r in result.results:
        print(f"[{r.distance:.4f}] {r.source_path}: {r.content[:150]!r}")

    print("\n=== get_source_metadata ===")
    meta = get_source_metadata(GetSourceMetadataInput(source=result.results[0].document_id))
    print(meta.model_dump())


if __name__ == "__main__":
    main()
