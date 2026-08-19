from app.research_mcp_server.db.metadata_store import create_report as _create
from app.research_mcp_server.schemas import CreateReportInput, CreateReportOutput


def create_report(input: CreateReportInput) -> CreateReportOutput:
    report_id, version = _create(job_id=input.job_id, content=input.content, is_final=input.is_final)
    return CreateReportOutput(report_id=report_id, version=version)
