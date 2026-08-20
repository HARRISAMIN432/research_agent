"""
Retrieval interface. Deliberately dependency-free of agent/LangGraph code —
this same function gets wrapped by agent/nodes/knowledge_retriever.py (Phase 3)
and by the MCP server's search_documents tool (Phase 6). Keep the signature stable.
"""
from dataclasses import dataclass

from sqlalchemy import select

from app.config import settings
from app.db.models import Chunk, Document
from app.db.session import get_session
from app.rag.embeddings import embed_query


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    source_path: str
    category: str
    content: str
    distance: float  # lower = more similar (cosine distance)


def retrieve(
    query: str,
    top_k: int | None = None,
    category: str | None = None,
) -> list[RetrievedChunk]:
    top_k = top_k or settings.retrieval_top_k
    query_vector = embed_query(query)

    with get_session() as session:
        distance_col = Chunk.embedding.cosine_distance(query_vector).label("distance")
        stmt = (
            select(Chunk, Document, distance_col)
            .join(Document, Chunk.document_id == Document.id)
            .order_by(distance_col)
            .limit(top_k)
        )
        if category:
            stmt = stmt.where(Document.category == category)

        rows = session.execute(stmt).all()

        return [
            RetrievedChunk(
                chunk_id=str(chunk.id),
                document_id=str(document.id),
                source_path=document.source_path,
                category=document.category,
                content=chunk.content,
                distance=float(distance),
            )
            for chunk, document, distance in rows
        ]
