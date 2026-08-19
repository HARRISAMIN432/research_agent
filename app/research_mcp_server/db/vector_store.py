"""
Vector search for the MCP server. Deliberately delegates to rag/retriever.py
(and rag/embeddings.py for retrieve_document's use case) rather than
reimplementing pgvector queries here — one retrieval implementation, two
callers (the agent's Phase 3 knowledge_retriever node, and this MCP tool).
If the two ever need to diverge, that's a sign search_documents should stop
delegating and own its own query — not yet.
"""
from sqlalchemy import select

from app.db.models import Chunk, Document
from app.db.session import get_session
from app.rag.retriever import RetrievedChunk, retrieve


def search_documents(query: str, top_k: int = 6, category: str | None = None) -> list[RetrievedChunk]:
    return retrieve(query, top_k=top_k, category=category)


def get_document_full_text(document_id: str) -> dict | None:
    with get_session() as session:
        document = session.get(Document, document_id)
        if document is None:
            return None
        chunks = session.execute(
            select(Chunk).where(Chunk.document_id == document.id).order_by(Chunk.chunk_index)
        ).scalars().all()
        return {
            "document_id": str(document.id),
            "source_path": document.source_path,
            "category": document.category,
            "title": document.title,
            "full_text": "\n\n".join(c.content for c in chunks),
        }
