from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application configuration loaded from
    environment variables and the .env file.
    """

    llm_provider: str = "groq"

    groq_api_key: str = ""

    groq_model: str = "openai/gpt-oss-20b"

    ollama_host: str = "http://localhost:11434"

    ollama_model: str = "llama3.2"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    chunk_size: int = 500

    chunk_overlap: int = 100

    retrieval_top_k: int = 5

    rerank_top_k: int = 3

    max_context_characters: int = 4000

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
