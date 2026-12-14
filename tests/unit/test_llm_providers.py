import pytest

from llm.factory import create_llm_provider
from llm.ollama_provider import OllamaProvider


class FakeOllamaClient:
    def __init__(self):
        self.received = None

    def chat(self, model, messages, options):
        self.received = {"model": model, "messages": messages, "options": options}

        return {"message": {"content": "Local answer."}}


def test_ollama_provider_sends_messages_and_temperature():
    client = FakeOllamaClient()
    provider = OllamaProvider(client=client)

    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "What is RAG?"},
    ]

    response = provider.chat(messages, temperature=0.2)

    assert response == "Local answer."
    assert client.received["messages"] == messages
    assert client.received["options"] == {"temperature": 0.2}


def test_ollama_provider_rejects_unknown_role():
    provider = OllamaProvider(client=FakeOllamaClient())

    with pytest.raises(ValueError):
        provider.chat([{"role": "tool", "content": "x"}])


def test_factory_returns_ollama_provider():
    assert isinstance(create_llm_provider("ollama"), OllamaProvider)


def test_factory_rejects_unknown_provider():
    with pytest.raises(ValueError):
        create_llm_provider("unknown")
