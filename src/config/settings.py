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

    # -----------------------------------
    # Voice interview coach
    # -----------------------------------

    # Folders with your study notes (HTML, Markdown, PDF, TXT).
    # Kept outside the repo because course material is private.
    knowledge_dirs: list[str] = ["knowledge_private"]

    knowledge_cache_dir: str = ".cache/knowledge"

    coach_data_dir: str = ".cache/coach"

    resume_path: str = "knowledge_private/resume.pdf"

    knowledge_chunk_size: int = 1000

    knowledge_chunk_overlap: int = 150

    # Fast model for the live conversation, stronger model for grading.
    interviewer_model: str = "openai/gpt-oss-20b"

    evaluator_model: str = "openai/gpt-oss-120b"

    fallback_models: list[str] = ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"]

    stt_model: str = "whisper-large-v3-turbo"

    # auto = Groq Orpheus if available, otherwise local Kokoro
    tts_engine: str = "auto"

    orpheus_model: str = "canopylabs/orpheus-v1-english"

    kokoro_model_path: str = "models/kokoro-v1.0.onnx"

    kokoro_voices_path: str = "models/voices-v1.0.bin"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
