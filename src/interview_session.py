from agents.evaluator import EvaluatorAgent
from agents.interviewer import InterviewerAgent
from evaluation.concept_tracker import ConceptTracker
from evaluation.performance_analyzer import PerformanceAnalyzer
from llm.factory import create_llm_provider
from memory.session_memory import InMemorySessionMemory


def main():

    print("\n================================")
    print("      GENAI INTERVIEW IQ")
    print("================================\n")

    llm = create_llm_provider()

    interviewer = InterviewerAgent(llm)
    evaluator = EvaluatorAgent(llm)

    memory = InMemorySessionMemory()

    analyzer = PerformanceAnalyzer(memory)

    concept_tracker = ConceptTracker()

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

        # Concepts a strong answer should cover.
        # Used by the deterministic relevance scorer.
        expected_concepts = interviewer.get_expected_concepts(
            question=question,
            topic=topic,
        )

        concept_tracker.add_concepts(expected_concepts)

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

        relevance = evaluation["tool_results"]["relevance_analysis"]

        print(f"\nConcept relevance: {relevance['score']}")
        print(f"Missed concepts: {', '.join(relevance['missing_concepts']) or 'none'}")

        print("\nFeedback:")
        print(llm_evaluation["interview_ready_feedback"])

        performance = analyzer.analyze()

        previous_questions.append(question)

        print("\n===== CURRENT PERFORMANCE =====\n")

        for key, value in performance.items():
            print(f"{key}: {value}")

        print("\n--------------------------------")

    print("\n===== SESSION SUMMARY =====\n")

    final_performance = analyzer.analyze()

    print(f"Questions answered: {final_performance['total_questions']}")
    print(f"Average score: {final_performance['average_overall_score']}")
    print(f"Concepts tested: {', '.join(concept_tracker.get_tested_concepts()) or 'none'}")
    print(f"Topics to revise: {', '.join(final_performance['missing_concepts']) or 'none'}")


if __name__ == "__main__":
    main()
