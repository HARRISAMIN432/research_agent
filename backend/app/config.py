from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLMs
    openai_api_key: str = ""

    google_api_key_1: str = ""
    google_api_key_2: str = ""
    google_api_key_3: str = ""
    google_api_key_4: str = ""

    groq_api_key_1: str = ""
    groq_api_key_2: str = ""
    groq_api_key_3: str = ""
    groq_api_key_4: str = ""

    tavily_api_key: str = ""

    fallback_model: str = "gpt-4o"
    primary_model: str = "gemini-3.1-flash-lite"
    gemini_model: str = "gemini-3.1-flash-lite"
    groq_model: str = "openai/gpt-oss-120b"
    openai_model: str = "gpt-4o"

    # Database
    database_url: str = ""

    # Embeddings
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # RAG
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_top_k: int = 6

    # Research MCP Server auth
    mcp_server_api_key: str = ""

    @property
    def groq_api_keys(self) -> list[str]:
        return [
            key
            for key in (
                self.groq_api_key_1,
                self.groq_api_key_2,
                self.groq_api_key_3,
                self.groq_api_key_4,
            )
            if key
        ]

    @property
    def google_api_keys(self) -> list[str]:
        return [
            key
            for key in (
                self.google_api_key_1,
                self.google_api_key_2,
                self.google_api_key_3,
                self.google_api_key_4,
            )
            if key
        ]


settings = Settings()