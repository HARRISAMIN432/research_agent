"""
Run: python -m rag.ingest
(Re)indexes everything under documents/. Idempotent per file: re-running on
an unchanged file is a no-op via a content hash check; a changed file has its
old chunks deleted and replaced.
"""
import hashlib
import logging
from pathlib import Path

from sqlalchemy import select

from app.db.models import Chunk, Document
from app.db.session import get_session
from app.rag.chunking import chunk_text
from app.rag.embeddings import embed_texts

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag.ingest")

DOCUMENTS_ROOT = Path(__file__).resolve().parent.parent / "documents"
CATEGORIES = ["company_docs", "technical_docs", "papers", "notes"]
SUPPORTED_EXTENSIONS = {".md", ".txt"}


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _iter_source_files():
    for category in CATEGORIES:
        category_dir = DOCUMENTS_ROOT / category
        if not category_dir.exists():
            continue
        for path in sorted(category_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                yield category, path


def ingest_file(session, category: str, path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    content_hash = _content_hash(text)
    source_path = str(path.relative_to(DOCUMENTS_ROOT.parent))

    existing = session.execute(
        select(Document).where(Document.source_path == source_path)
    ).scalar_one_or_none()

    if existing and existing.doc_metadata.get("content_hash") == content_hash:
        logger.info("Unchanged, skipping: %s", source_path)
        return

    if existing:
        logger.info("Changed, re-indexing: %s", source_path)
        session.delete(existing)
        session.flush()

    document = Document(
        source_path=source_path,
        category=category,
        title=path.stem,
        doc_metadata={"content_hash": content_hash},
    )
    session.add(document)
    session.flush()  # get document.id

    chunks = chunk_text(text)
    if not chunks:
        logger.warning("No chunks produced for %s (empty file?)", source_path)
        return

    vectors = embed_texts(chunks)
    for i, (chunk_content, vector) in enumerate(zip(chunks, vectors)):
        session.add(
            Chunk(
                document_id=document.id,
                chunk_index=i,
                content=chunk_content,
                embedding=vector,
                chunk_metadata={"category": category},
            )
        )
    logger.info("Indexed %s: %d chunks", source_path, len(chunks))


def run() -> None:
    files = list(_iter_source_files())
    if not files:
        logger.warning(
            "No documents found under %s. Add .md/.txt files to documents/<category>/ first.",
            DOCUMENTS_ROOT,
        )
        return

    with get_session() as session:
        for category, path in files:
            ingest_file(session, category, path)

    logger.info("Ingestion complete: %d file(s) processed.", len(files))


if __name__ == "__main__":
    run()
