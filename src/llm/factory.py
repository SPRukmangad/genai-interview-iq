from config.settings import settings
from llm.base import BaseLLMProvider


def create_llm_provider(provider: str | None = None) -> BaseLLMProvider:
    """
    Returns the LLM provider selected in settings (LLM_PROVIDER in .env).

    The agents and the RAG generator only depend on BaseLLMProvider,
    so switching providers needs no code change.
    """

    provider = (provider or settings.llm_provider).lower()

    if provider == "groq":
        from llm.groq_provider import GroqProvider

        return GroqProvider()

    if provider == "ollama":
        from llm.ollama_provider import OllamaProvider

        return OllamaProvider()

    raise ValueError(f"Unsupported LLM provider: {provider}")
