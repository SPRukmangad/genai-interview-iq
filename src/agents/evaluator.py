import json

from llm.base import BaseLLMProvider
from tools.filler_detector import detect_filler_words
from tools.relevance_scorer import score_relevance
from tools.star_checker import check_star_structure


class EvaluatorAgent:
    """
    Evaluates candidate interview answers using
    deterministic tools and an LLM.
    """

    SYSTEM_PROMPT = """
        You are an expert technical interview evaluator for GenAI Engineering roles.

        Evaluate the candidate's answer using both your own reasoning
        and the provided deterministic tool results.

        You must evaluate the answer on these dimensions:

        1. technical_accuracy
        2. concept_coverage
        3. depth
        4. communication

        Each score must be between 0 and 100.

        Scoring guidance:

        technical_accuracy:
        - Are the technical statements correct?
        - Are there misconceptions?

        concept_coverage:
        - Does the answer cover the important concepts required
        to answer the question?

        depth:
        - Does the candidate explain concepts beyond surface-level
        keyword mentions?
        - Are reasoning, trade-offs, and implementation details included?

        communication:
        - Is the answer clear, structured, concise, and easy to follow?

        overall_score:
        Calculate an overall assessment from all dimensions.

        Also identify:

        - strengths
        - weaknesses
        - missing_concepts
        - how_to_improve

        IMPORTANT:
        Return your response in valid JSON only.

        Use exactly this structure:

        {
            "scores": {
                "technical_accuracy": 0,
                "concept_coverage": 0,
                "depth": 0,
                "communication": 0,
                "overall_score": 0
            },
            "strengths": [],
            "weaknesses": [],
            "missing_concepts": [],
            "how_to_improve": [],
            "interview_ready_feedback": ""
        }

        Do not wrap the JSON in markdown.
        Do not add explanations outside the JSON.
        """

    def __init__(self, llm: BaseLLMProvider):
        self.llm = llm

    @staticmethod
    def parse_json_response(response: str) -> dict:
        """
        Parse the LLM response as JSON.

        Models sometimes wrap JSON in ```json fences or add a
        sentence before it, even when told not to. So we take
        the text between the first '{' and the last '}'.
        """

        start = response.find("{")
        end = response.rfind("}")

        if start == -1 or end == -1:
            raise json.JSONDecodeError("No JSON object found", response, 0)

        return json.loads(response[start : end + 1])

    def evaluate(
        self,
        question: str,
        answer: str,
        expected_concepts: list[str],
        question_type: str = "technical",
    ) -> dict:

        filler_result = detect_filler_words(answer)

        star_result = check_star_structure(answer)

        relevance_result = score_relevance(
            question=question,
            answer=answer,
            expected_concepts=expected_concepts,
        )

        evaluation_context = f"""
            Question:
            {question}

            Candidate Answer:
            {answer}

            Question Type:
            {question_type}

            Filler Word Analysis:
            {filler_result}

            STAR Structure Analysis:
            {star_result}

            Relevance Analysis:
            {relevance_result}
            """

        messages = [
            {
                "role": "system",
                "content": self.SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": evaluation_context,
            },
        ]

        feedback = self.llm.chat(messages)

        try:
            structured_feedback = self.parse_json_response(feedback)

        except json.JSONDecodeError:
            structured_feedback = {
                "scores": {
                    "technical_accuracy": 0,
                    "concept_coverage": 0,
                    "depth": 0,
                    "communication": 0,
                    "overall_score": 0,
                },
                "strengths": [],
                "weaknesses": [],
                "missing_concepts": [],
                "how_to_improve": [],
                "interview_ready_feedback": feedback,
            }

        return {
            "question": question,
            "answer": answer,
            "question_type": question_type,
            "expected_concepts": expected_concepts,
            "tool_results": {
                "filler_analysis": filler_result,
                "star_analysis": star_result,
                "relevance_analysis": relevance_result,
            },
            "llm_evaluation": structured_feedback,
        }
