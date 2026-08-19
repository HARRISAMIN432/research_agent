from app.research_mcp_server.db.metadata_store import save_research as _save
from app.research_mcp_server.schemas import SaveResearchInput, SaveResearchOutput


def save_research(input: SaveResearchInput) -> SaveResearchOutput:
    ref = _save(
        job_id=input.job_id,
        subtask_id=input.subtask_id,
        source=input.source,
        content=input.content,
        title=input.title,
    )
    return SaveResearchOutput(saved=True, finding_ref=ref)
