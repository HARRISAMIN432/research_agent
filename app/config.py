"""Central config. Every module reads settings from here — never os.getenv() directly elsewhere."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLMs
    openai_api_key: str = ""
    google_api_key: str = ""
    fallback_model: str = "gpt-4o"
    primary_model: str = "gemini-3.1-flash-lite"

    # Database
    database_url: str = "postgresql+psycopg://research:research_dev_password@localhost:5432/research_agent"

    # Embeddings
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # RAG
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_top_k: int = 6

    # Research MCP Server auth (streamable-http transport only — stdio is a
    # local subprocess pipe and the mcp SDK's auth layer is HTTP-only, so it
    # never applies there). Static bearer token, not full OAuth: enough to
    # stop an unauthenticated caller reaching the server over the network,
    # without pulling in an external auth server this project doesn't have.
    # Empty string = auth disabled (matches previous behavior; fine for
    # stdio/local use, NOT fine for a network-reachable streamable-http
    # deployment — server.py refuses to start with streamable-http + no key).
    mcp_server_api_key: str = ""


settings = Settings()