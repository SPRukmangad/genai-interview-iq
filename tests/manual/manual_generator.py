from langchain_groq import ChatGroq

from config import settings
from rag.generator import Generator


def main():

    llm = ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=0.7,
    )

    generator = Generator(llm=llm)

    question = "How does similarity search work in RAG?"

    context = """
    ```

    Similarity search compares the embedding of a user query
    with embeddings of stored document chunks.

    The most similar chunks are retrieved using similarity
    metrics such as cosine similarity, dot product, or
    Euclidean distance.

    These chunks are then passed to the language model.
    """

    answer = generator.generate(
        question=question,
        context=context,
    )

    print("\n===== ANSWER =====\n")
    print(answer)


if __name__ == "__main__":
    main()
