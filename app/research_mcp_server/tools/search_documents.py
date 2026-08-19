from app.research_mcp_server.db.vector_store import search_documents as _search
from app.research_mcp_server.schemas import (
    SearchDocumentsInput,
    SearchDocumentsOutput,
    SearchDocumentsResultItem,
)


def search_documents(input: SearchDocumentsInput) -> SearchDocumentsOutput:
    results = _search(input.query, top_k=input.top_k, category=input.category)
    return SearchDocumentsOutput(
        results=[
            SearchDocumentsResultItem(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                source_path=r.source_path,
                category=r.category,
                content=r.content,
                distance=r.distance,
            )
            for r in results
        ]
    )
