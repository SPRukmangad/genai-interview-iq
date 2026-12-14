from ollama import Client

from config.settings import settings
from llm.base import BaseLLMProvider


class OllamaProvider(BaseLLMProvider):
    """
    Local LLM provider using Ollama.

    Useful for running the project fully offline
    and without API costs.
    """

    def __init__(self, client: Client | None = None):
        self.client = client or Client(host=settings.ollama_host)
        self.model = settings.ollama_model

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
    ) -> str:

        for message in messages:
            if message["role"] not in ("system", "user", "assistant"):
                raise ValueError(f"Unsupported message role: {message['role']}")

        response = self.client.chat(
            model=self.model,
            messages=messages,
            options={
                "temperature": temperature,
            },
        )

        return response["message"]["content"]
