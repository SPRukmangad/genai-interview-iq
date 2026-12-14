from agents.interviewer import InterviewerAgent
from llm.groq_provider import GroqProvider


def main():

    llm = GroqProvider()

    interviewer = InterviewerAgent(llm)

    performance = {
        "total_questions": 1,
        "average_overall_score": 78.0,
        "average_technical_accuracy": 95.0,
        "average_concept_coverage": 90.0,
        "average_depth": 50.0,
        "average_communication": 85.0,
        "total_fillers": 0,
        "top_weaknesses": [
            "Answer is very brief and lacks detail",
            "Missing discussion of prompt construction",
            "No mention of reranking",
        ],
        "missing_concepts": [
            "Reranking techniques",
            "Prompt design",
            "RAG evaluation metrics",
        ],
    }

    previous_questions = ["Explain how RAG works."]

    question = interviewer.generate_question(
        performance=performance,
        topic="RAG",
        previous_questions=previous_questions,
    )

    print("\n===== NEXT INTERVIEW QUESTION =====\n")

    print(question)


if __name__ == "__main__":
    main()
