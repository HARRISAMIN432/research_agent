"""
Research MCP Server entrypoint. Run standalone for manual testing:

    python -m research_mcp_server.server --transport stdio

Registers six tools: search_documents, retrieve_document, search_notes,
save_research, create_report, get_source_metadata. Each tool function in
tools/ takes and returns a Pydantic model from schemas.py — the FastMCP
decorator handles turning that into the MCP tool call/result shape.

IMPORTANT: verify this against the MCP SDK version you actually install —
the protocol/SDK moved fast through 2026 (stateless core, auth changes,
tasks in the July 2026 spec). This targets the `mcp` Python SDK's FastMCP
server API as of when this was written; check `mcp` package docs/changelog
before assuming this still matches current APIs.

Auth: static bearer-token check via `mcp.server.auth.provider.TokenVerifier`
+ `mcp.server.auth.settings.AuthSettings`, the mechanism documented at
py.sdk.modelcontextprotocol.io for this SDK's FastMCP. Deliberately not full
OAuth (no issuer/authorization server exists for this project) — a single
shared token from config, checked against the Authorization header. This is
an HTTP-only concern in this SDK: stdio transport never goes through
token_verifier at all, so `--transport stdio` behaves exactly as before.
Only `--transport streamable-http` is gated, and it now refuses to start
without `MCP_SERVER_API_KEY` set, since an unauthenticated server reachable
over a network was the known limitation this closes.
"""
import argparse
import logging

from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.fastmcp import FastMCP
from pydantic import AnyHttpUrl

from app.config import settings
from app.research_mcp_server.schemas import (
    CreateReportInput,
    GetSourceMetadataInput,
    RetrieveDocumentInput,
    SaveResearchInput,
    SearchDocumentsInput,
    SearchNotesInput,
)
from app.research_mcp_server.tools.create_report import create_report as _create_report
from app.research_mcp_server.tools.get_source_metadata import get_source_metadata as _get_source_metadata
from app.research_mcp_server.tools.retrieve_document import retrieve_document as _retrieve_document
from app.research_mcp_server.tools.save_research import save_research as _save_research
from app.research_mcp_server.tools.search_documents import search_documents as _search_documents
from app.research_mcp_server.tools.search_notes import search_notes as _search_notes

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("research_mcp_server")


class StaticTokenVerifier(TokenVerifier):
    """Single shared-secret bearer token, compared against config.settings.

    Not OAuth — there's no separate authorization server in this project.
    This is the minimal fix for "MCP server has zero auth" (GAPS.md): a
    caller over streamable-http must present the configured token, or every
    tool call is rejected. Rotate by changing MCP_SERVER_API_KEY and
    restarting the server; there's no revocation/expiry beyond that.
    """

    def __init__(self, expected_token: str):
        self._expected_token = expected_token

    async def verify_token(self, token: str) -> AccessToken | None:
        if token == self._expected_token:
            return AccessToken(token=token, client_id="research-mcp-client", scopes=["research:all"])
        return None


def _build_mcp() -> FastMCP:
    if settings.mcp_server_api_key:
        return FastMCP(
            "research-mcp-server",
            token_verifier=StaticTokenVerifier(settings.mcp_server_api_key),
            auth=AuthSettings(
                issuer_url=AnyHttpUrl("http://localhost"),  # no real auth server; token is checked locally
                resource_server_url=AnyHttpUrl("http://localhost"),
                required_scopes=["research:all"],
            ),
        )
    # No key configured: unauthenticated, same as previous behavior. Fine for
    # stdio/local use; main() below refuses to serve streamable-http this way.
    return FastMCP("research-mcp-server")


mcp = _build_mcp()


@mcp.tool()
def search_documents(input: SearchDocumentsInput) -> dict:
    """Similarity search over the knowledge base, optionally filtered by category
    (company_docs, technical_docs, papers, notes)."""
    return _search_documents(input).model_dump()


@mcp.tool()
def retrieve_document(input: RetrieveDocumentInput) -> dict:
    """Fetch a document's full reconstructed text by document_id."""
    return _retrieve_document(input).model_dump()


@mcp.tool()
def search_notes(input: SearchNotesInput) -> dict:
    """Similarity search scoped to personal notes only."""
    return _search_notes(input).model_dump()


@mcp.tool()
def save_research(input: SaveResearchInput) -> dict:
    """Persist a raw research finding against a research job."""
    return _save_research(input).model_dump()


@mcp.tool()
def create_report(input: CreateReportInput) -> dict:
    """Persist a report draft (or final version) for a research job."""
    return _create_report(input).model_dump()


@mcp.tool()
def get_source_metadata(input: GetSourceMetadataInput) -> dict:
    """Look up whether a source (URL or document_id) is known, and its metadata."""
    return _get_source_metadata(input).model_dump()


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--transport",
        default="stdio",
        choices=["stdio", "streamable-http"],
    )

    parser.add_argument(
        "--host",
        default="127.0.0.1",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8000,
    )

    args = parser.parse_args()

    if args.transport == "streamable-http" and not settings.mcp_server_api_key:
        raise SystemExit(
            "Refusing to start research-mcp-server on --transport streamable-http "
            "without MCP_SERVER_API_KEY set. Set MCP_SERVER_API_KEY in .env, "
            "or use --transport stdio for local use."
        )

    logger.info(
        "Starting research-mcp-server on transport=%s host=%s port=%s (auth=%s)",
        args.transport,
        args.host,
        args.port,
        "enabled" if settings.mcp_server_api_key else "disabled",
    )

    if args.transport == "streamable-http":
        import uvicorn

        app = mcp.streamable_http_app()

        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
        )
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()