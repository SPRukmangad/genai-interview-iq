import json

from agents.evaluator import EvaluatorAgent
from agents.interviewer import InterviewerAgent


class FakeLLM:
    """
    Returns a fixed response and records what it received.
    """

    def __init__(self, response: str):
        self.response = response
        self.received_messages = None
        self.received_temperature = None

    def chat(self, messages, temperature: float = 0.7) -> str:
        self.received_messages = messages
        self.received_temperature = temperature

        return self.response


VALID_EVALUATION = {
    "scores": {
        "technical_accuracy": 80,
        "concept_coverage": 70,
        "depth": 60,
        "communication": 90,
        "overall_score": 75,
    },
    "strengths": ["Clear definition"],
    "weaknesses": ["No trade-offs"],
    "missing_concepts": ["reranking"],
    "how_to_improve": ["Discuss reranking"],
    "interview_ready_feedback": "Good start.",
}


# -------------------------
# Evaluator agent
# -------------------------


def test_evaluator_parses_json_response():
    llm = FakeLLM(json.dumps(VALID_EVALUATION))
    evaluator = EvaluatorAgent(llm)

    result = evaluator.evaluate(
        question="What is RAG?",
        answer="Basically RAG combines retrieval with generation.",
        expected_concepts=["retrieval", "generation", "reranking"],
    )

    assert result["llm_evaluation"]["scores"]["overall_score"] == 75
    assert result["tool_results"]["filler_analysis"]["total_fillers"] == 1
    assert result["tool_results"]["relevance_analysis"]["missing_concepts"] == ["reranking"]


def test_evaluator_handles_json_wrapped_in_markdown():
    llm = FakeLLM("Here you go:\n```json\n" + json.dumps(VALID_EVALUATION) + "\n```")
    evaluator = EvaluatorAgent(llm)

    result = evaluator.evaluate("Q", "A", expected_concepts=[])

    assert result["llm_evaluation"]["scores"]["depth"] == 60


def test_evaluator_falls_back_when_response_is_not_json():
    llm = FakeLLM("I cannot evaluate this.")
    evaluator = EvaluatorAgent(llm)

    result = evaluator.evaluate("Q", "A", expected_concepts=[])

    assert result["llm_evaluation"]["scores"]["overall_score"] == 0
    assert result["llm_evaluation"]["interview_ready_feedback"] == "I cannot evaluate this."


def test_evaluator_sends_tool_results_to_llm():
    llm = FakeLLM(json.dumps(VALID_EVALUATION))
    evaluator = EvaluatorAgent(llm)

    evaluator.evaluate("What is RAG?", "Um, retrieval.", expected_concepts=["retrieval"])

    user_message = llm.received_messages[1]["content"]

    assert "Filler Word Analysis" in user_message
    assert "Relevance Analysis" in user_message


# -------------------------
# Interviewer agent
# -------------------------


def test_interviewer_includes_previous_questions_and_performance():
    llm = FakeLLM("  What is chunk overlap?  ")
    interviewer = InterviewerAgent(llm)

    question = interviewer.generate_question(
        performance={"average_overall_score": 35},
        topic="RAG",
        previous_questions=["What is RAG?"],
    )

    prompt = llm.received_messages[1]["content"]

    assert question == "What is chunk overlap?"
    assert "What is RAG?" in prompt
    assert "average_overall_score" in prompt


def test_interviewer_parses_expected_concepts():
    llm = FakeLLM('["chunking", "embeddings", "reranking"]')
    interviewer = InterviewerAgent(llm)

    concepts = interviewer.get_expected_concepts("How does RAG retrieval work?", topic="RAG")

    assert concepts == ["chunking", "embeddings", "reranking"]
    assert llm.received_temperature == 0.0


def test_interviewer_returns_empty_concepts_on_bad_response():
    llm = FakeLLM("Sorry, I can't do that.")
    interviewer = InterviewerAgent(llm)

    assert interviewer.get_expected_concepts("Q") == []
