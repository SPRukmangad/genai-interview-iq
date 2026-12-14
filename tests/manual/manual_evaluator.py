import json

from agents.evaluator import EvaluatorAgent
from llm.groq_provider import GroqProvider


def main():

    llm = GroqProvider()

    evaluator = EvaluatorAgent(llm)

    question = "Explain how RAG works."

    answer = """
Basically, RAG combines retrieval and generation.

First, documents are converted into embeddings and stored
in a vector database.

When a user asks a question, similarity search retrieves
relevant documents.

The retrieved context is then passed to the LLM so it can
generate a grounded answer.
"""

    expected_concepts = [
        "retrieval",
        "generation",
        "embeddings",
        "vector database",
        "similarity search",
        "context",
        "LLM",
    ]

    result = evaluator.evaluate(
        question=question,
        answer=answer,
        expected_concepts=expected_concepts,
        question_type="technical",
    )

    print("\n===== TOOL RESULTS =====\n")

    for tool_name, tool_result in result["tool_results"].items():
        print(f"{tool_name}:")
        print(tool_result)
        print()

    print("\n===== STRUCTURED LLM EVALUATION =====\n")

    print(
        json.dumps(
            result["llm_evaluation"],
            indent=4,
        )
    )


if __name__ == "__main__":
    main()
