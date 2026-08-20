from app.research_mcp_server.db.vector_store import get_document_full_text
from app.research_mcp_server.schemas import RetrieveDocumentInput, RetrieveDocumentOutput


def retrieve_document(input: RetrieveDocumentInput) -> RetrieveDocumentOutput:
    result = get_document_full_text(input.document_id)
    if result is None:
        raise ValueError(f"No document with id {input.document_id}")
    return RetrieveDocumentOutput(**result)
