import sys

sys.path.append("src")

from llm.groq_provider import GroqProvider


def main():
    llm = GroqProvider()

    response = llm.chat(
        messages=[
            {"role": "system", "content": "You are an expert GenAI engineer."},
            {"role": "user", "content": "Explain RAG in simple terms."},
        ]
    )

    print("\nAI Response:\n")
    print(response)


if __name__ == "__main__":
    main()
