from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from config.settings import settings
from llm.base import BaseLLMProvider


class GroqProvider(BaseLLMProvider):
    """
    Groq LLM provider implemented using LangChain ChatGroq.
    """

    def __init__(self):
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is not set. Add it to your .env file.")

        self.client = ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
    ) -> str:

        langchain_messages = []

        for message in messages:
            role = message["role"]
            content = message["content"]

            if role == "system":
                langchain_messages.append(
                    SystemMessage(
                        content=content,
                    )
                )

            elif role == "user":
                langchain_messages.append(
                    HumanMessage(
                        content=content,
                    )
                )

            else:
                raise ValueError(f"Unsupported message role: {role}")

        model = self.client.bind(
            temperature=temperature,
        )

        response = model.invoke(
            langchain_messages,
        )

        return response.content
