from agents.evaluator import EvaluatorAgent
from evaluation.performance_analyzer import PerformanceAnalyzer
from llm.groq_provider import GroqProvider
from memory.session_memory import InMemorySessionMemory


def main():

    llm = GroqProvider()

    evaluator = EvaluatorAgent(llm)

    session = InMemorySessionMemory()

    question = "Explain how RAG works."

    answer = """
    RAG combines retrieval and generation.
    Documents are converted into embeddings and stored
    in a vector database.

    Similarity search retrieves relevant context,
    which is passed to the LLM.
    """

    evaluation = evaluator.evaluate(
        question=question,
        answer=answer,
        expected_concepts=[
            "retrieval",
            "generation",
            "embeddings",
            "vector database",
            "similarity search",
            "context",
            "LLM",
        ],
    )

    interaction = {
        "question": question,
        "answer": answer,
        "evaluation": evaluation,
    }

    session.add_interaction(interaction)

    print("\n===== SESSION HISTORY =====\n")
    print(session.get_history())

    print("\n===== SESSION SUMMARY =====\n")
    print(session.get_session_summary())

    analyzer = PerformanceAnalyzer(session)

    print("\n===== PERFORMANCE ANALYSIS =====\n")

    performance = analyzer.analyze()

    for key, value in performance.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
