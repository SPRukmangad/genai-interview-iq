class Generator:
    """
    Generates grounded answers using retrieved context
    and an LLM provider.
    """

    def __init__(self, llm):
        self.llm = llm

    def generate(
        self,
        question: str,
        context: str,
    ) -> str:

        messages = [
            {
                "role": "system",
                "content": """
    ```

    You are a helpful GenAI interview preparation assistant.

    Answer the user's question using only the provided context.

    If the answer is not available in the context,
    say that you do not have enough information in the
    knowledge base.

    Do not invent information.
    """,
            },
            {
                "role": "user",
                "content": f"""
    Context:

    {context}

    Question:

    {question}
    """,
            },
        ]

        return self.llm.chat(messages)
