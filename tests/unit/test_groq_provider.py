from types import SimpleNamespace

import pytest

from llm.groq_provider import GroqProvider


class FakeModel:
    def __init__(self):
        self.received_messages = None

    def invoke(
        self,
        messages,
    ):
        self.received_messages = messages

        return SimpleNamespace(content="This is a generated response.")


class FakeClient:
    def __init__(self):
        self.received_temperature = None
        self.fake_model = FakeModel()

    def bind(
        self,
        temperature: float,
    ):
        self.received_temperature = temperature

        return self.fake_model


def create_provider_with_fake_client():
    provider = GroqProvider.__new__(GroqProvider)

    fake_client = FakeClient()

    provider.client = fake_client

    return provider, fake_client


def test_chat_converts_system_and_user_messages():
    provider, fake_client = create_provider_with_fake_client()

    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant.",
        },
        {
            "role": "user",
            "content": "What is RAG?",
        },
    ]

    provider.chat(
        messages=messages,
    )

    received_messages = fake_client.fake_model.received_messages

    assert len(received_messages) == 2

    assert received_messages[0].content == ("You are a helpful assistant.")

    assert received_messages[1].content == ("What is RAG?")


def test_chat_binds_correct_temperature():
    provider, fake_client = create_provider_with_fake_client()

    provider.chat(
        messages=[
            {
                "role": "user",
                "content": "What is RAG?",
            }
        ],
        temperature=0.3,
    )

    assert fake_client.received_temperature == 0.3


def test_chat_returns_response_content():
    provider, _ = create_provider_with_fake_client()

    response = provider.chat(
        messages=[
            {
                "role": "user",
                "content": "What is RAG?",
            }
        ]
    )

    assert response == "This is a generated response."


def test_chat_raises_error_for_unsupported_role():
    provider, _ = create_provider_with_fake_client()

    messages = [
        {
            "role": "assistant",
            "content": "Previous answer",
        }
    ]

    with pytest.raises(
        ValueError,
        match="Unsupported message role: assistant",
    ):
        provider.chat(
            messages=messages,
        )


def test_chat_uses_default_temperature():
    provider, fake_client = create_provider_with_fake_client()

    provider.chat(
        messages=[
            {
                "role": "user",
                "content": "Test question",
            }
        ]
    )

    assert fake_client.received_temperature == 0.7
