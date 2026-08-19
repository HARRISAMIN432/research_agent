"""Chunking strategy. Keep size/overlap constants here only."""
import tiktoken

from app.config import settings

_encoder = tiktoken.get_encoding("cl100k_base")


def chunk_text(text: str, chunk_size: int | None = None, overlap: int | None = None) -> list[str]:
    """Token-based sliding-window chunking. Same strategy for all doc types for now —
    if papers/ vs notes/ need different handling later (e.g. section-aware chunking
    for papers), branch by category here rather than in ingest.py."""
    chunk_size = chunk_size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    tokens = _encoder.encode(text)
    if not tokens:
        return []

    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunks.append(_encoder.decode(chunk_tokens))
        if end == len(tokens):
            break
        start = end - overlap
    return chunks
