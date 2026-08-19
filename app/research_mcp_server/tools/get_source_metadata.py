from app.research_mcp_server.db.metadata_store import get_source_metadata as _get
from app.research_mcp_server.schemas import GetSourceMetadataInput, GetSourceMetadataOutput


def get_source_metadata(input: GetSourceMetadataInput) -> GetSourceMetadataOutput:
    return GetSourceMetadataOutput(**_get(input.source))
