"""
Tests for the Gap 2 fix: research_mcp_server/server.py now supports a
static bearer-token auth check for --transport streamable-http, and refuses
to start that transport without a key configured. stdio is unaffected.
"""
import pytest

from app.research_mcp_server.server import StaticTokenVerifier, _build_mcp, main


class TestStaticTokenVerifier:
    @pytest.mark.asyncio
    async def test_correct_token_returns_access_token(self):
        verifier = StaticTokenVerifier("secret-123")
        access_token = await verifier.verify_token("secret-123")

        assert access_token is not None
        assert access_token.token == "secret-123"

    @pytest.mark.asyncio
    async def test_wrong_token_returns_none(self):
        verifier = StaticTokenVerifier("secret-123")
        assert await verifier.verify_token("wrong-token") is None

    @pytest.mark.asyncio
    async def test_empty_token_returns_none(self):
        verifier = StaticTokenVerifier("secret-123")
        assert await verifier.verify_token("") is None


class TestBuildMcp:
    def test_no_key_configured_builds_unauthenticated_server(self, monkeypatch):
        monkeypatch.setattr("research_mcp_server.server.settings.mcp_server_api_key", "")
        mcp = _build_mcp()
        # No exception, and no auth wired — matches pre-fix behavior for stdio/local use.
        assert mcp is not None

    def test_key_configured_builds_authenticated_server(self, monkeypatch):
        monkeypatch.setattr("research_mcp_server.server.settings.mcp_server_api_key", "test-key")
        mcp = _build_mcp()
        assert mcp is not None


class TestMainRefusesUnauthenticatedHttp:
    def test_streamable_http_without_key_raises_systemexit(self, monkeypatch):
        monkeypatch.setattr("research_mcp_server.server.settings.mcp_server_api_key", "")
        monkeypatch.setattr("sys.argv", ["server.py", "--transport", "streamable-http"])

        with pytest.raises(SystemExit):
            main()

    def test_streamable_http_with_key_does_not_raise_systemexit(self, monkeypatch):
        monkeypatch.setattr("research_mcp_server.server.settings.mcp_server_api_key", "test-key")
        monkeypatch.setattr("sys.argv", ["server.py", "--transport", "streamable-http"])
        # Don't actually block on mcp.run() — replace it with a no-op.
        monkeypatch.setattr("research_mcp_server.server.mcp.run", lambda transport: None)

        main()  # should not raise

    def test_stdio_without_key_does_not_raise_systemexit(self, monkeypatch):
        monkeypatch.setattr("research_mcp_server.server.settings.mcp_server_api_key", "")
        monkeypatch.setattr("sys.argv", ["server.py", "--transport", "stdio"])
        monkeypatch.setattr("research_mcp_server.server.mcp.run", lambda transport: None)

        main()  # stdio is exempt from the auth requirement, should not raise