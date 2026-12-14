from agents.evaluator import EvaluatorAgent
from agents.interviewer import InterviewerAgent
from evaluation.performance_analyzer import PerformanceAnalyzer
from llm.groq_provider import GroqProvider
from memory.session_memory import InMemorySessionMemory


def main():

    print("\n================================")
    print("      GENAI INTERVIEW IQ")
    print("================================\n")

    llm = GroqProvider()

    interviewer = InterviewerAgent(llm)
    evaluator = EvaluatorAgent(llm)

    memory = InMemorySessionMemory()

    analyzer = PerformanceAnalyzer(memory)

    topic = input("Enter interview topic (example: RAG, LLM, Agents): ")

    print("\nInterview started.")
    print("Type 'exit' anytime to finish.\n")

    performance = None
    previous_questions = []

    while True:
        question = interviewer.generate_question(
            performance=performance,
            topic=topic,
            previous_questions=previous_questions,
        )

        print("\nINTERVIEWER:")
        print(question)

        answer = input("\nYOUR ANSWER:\n")

        if answer.lower() == "exit":
            break

        # Temporary expected concepts
        # We will improve this later using RAG
        expected_concepts = []

        evaluation = evaluator.evaluate(
            question=question,
            answer=answer,
            expected_concepts=expected_concepts,
            question_type="technical",
        )

        memory.add_interaction(
            {
                "question": question,
                "answer": answer,
                "evaluation": evaluation,
            }
        )

        print("\n===== EVALUATION =====\n")

        llm_evaluation = evaluation["llm_evaluation"]

        scores = llm_evaluation["scores"]

        for metric, score in scores.items():
            print(f"{metric}: {score}")

        print("\nFeedback:")
        print(llm_evaluation["interview_ready_feedback"])

        performance = analyzer.analyze()

        previous_questions.append(question)

        print("\n===== CURRENT PERFORMANCE =====\n")

        for key, value in performance.items():
            print(f"{key}: {value}")

        print("\n--------------------------------")


if __name__ == "__main__":
    main()
