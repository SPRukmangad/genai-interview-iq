from rag.generator import Generator


class FakeLLM:
    def __init__(self):
        self.received_messages = None
        self.response = "Fake generated answer"

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
    ) -> str:

        self.received_messages = messages

        return self.response


def test_generate_calls_llm_with_messages():

    fake_llm = FakeLLM()

    generator = Generator(
        llm=fake_llm,
    )

    question = "What is RAG?"

    context = "RAG combines retrieval with generation."

    generator.generate(
        question=question,
        context=context,
    )

    assert fake_llm.received_messages is not None

    assert len(fake_llm.received_messages) == 2


def test_generate_creates_correct_system_message():

    fake_llm = FakeLLM()

    generator = Generator(
        llm=fake_llm,
    )

    generator.generate(
        question="What is RAG?",
        context="Some context",
    )

    system_message = fake_llm.received_messages[0]

    assert system_message["role"] == "system"

    assert "provided context" in system_message["content"]

    assert "Do not invent information" in system_message["content"]


def test_generate_includes_context_in_user_message():

    fake_llm = FakeLLM()

    generator = Generator(
        llm=fake_llm,
    )

    context = "RAG retrieves relevant documents before generation."

    generator.generate(
        question="How does RAG work?",
        context=context,
    )

    user_message = fake_llm.received_messages[1]

    assert user_message["role"] == "user"

    assert context in user_message["content"]


def test_generate_includes_question_in_user_message():

    fake_llm = FakeLLM()

    generator = Generator(
        llm=fake_llm,
    )

    question = "What is a vector database?"

    generator.generate(
        question=question,
        context="Some context",
    )

    user_message = fake_llm.received_messages[1]

    assert question in user_message["content"]


def test_generate_returns_llm_response():

    fake_llm = FakeLLM()

    fake_llm.response = "A vector database stores and searches embeddings."

    generator = Generator(
        llm=fake_llm,
    )

    result = generator.generate(
        question="What is a vector database?",
        context="Vector databases store embeddings.",
    )

    assert result == ("A vector database stores and searches embeddings.")
