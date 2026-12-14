from collections import Counter


class PerformanceAnalyzer:
    """
    Analyzes interview session history and identifies
    performance patterns across multiple questions.
    """

    def __init__(self, memory):
        self.memory = memory

    def analyze(self) -> dict:

        history = self.memory.get_history()

        if not history:
            return {
                "total_questions": 0,
                "average_overall_score": 0,
                "average_technical_accuracy": 0,
                "average_concept_coverage": 0,
                "average_depth": 0,
                "average_communication": 0,
                "total_fillers": 0,
                "top_weaknesses": [],
                "missing_concepts": [],
            }

        overall_scores = []
        technical_scores = []
        concept_coverage_scores = []
        depth_scores = []
        communication_scores = []

        total_fillers = 0
        all_weaknesses = []
        all_missing_concepts = []

        for interaction in history:
            evaluation = interaction["evaluation"]

            # -------------------------
            # LLM STRUCTURED SCORES
            # -------------------------

            scores = evaluation["llm_evaluation"]["scores"]

            overall_scores.append(scores["overall_score"])

            technical_scores.append(scores["technical_accuracy"])

            concept_coverage_scores.append(scores["concept_coverage"])

            depth_scores.append(scores["depth"])

            communication_scores.append(scores["communication"])

            # -------------------------
            # DETERMINISTIC TOOL DATA
            # -------------------------

            tool_results = evaluation["tool_results"]

            total_fillers += tool_results["filler_analysis"]["total_fillers"]

            # -------------------------
            # LLM WEAKNESSES
            # -------------------------

            llm_evaluation = evaluation["llm_evaluation"]

            all_weaknesses.extend(llm_evaluation.get("weaknesses", []))

            all_missing_concepts.extend(llm_evaluation.get("missing_concepts", []))

        weakness_counts = Counter(all_weaknesses)

        missing_concept_counts = Counter(all_missing_concepts)

        return {
            "total_questions": len(history),
            "average_overall_score": round(
                sum(overall_scores) / len(overall_scores),
                2,
            ),
            "average_technical_accuracy": round(
                sum(technical_scores) / len(technical_scores),
                2,
            ),
            "average_concept_coverage": round(
                sum(concept_coverage_scores) / len(concept_coverage_scores),
                2,
            ),
            "average_depth": round(
                sum(depth_scores) / len(depth_scores),
                2,
            ),
            "average_communication": round(
                sum(communication_scores) / len(communication_scores),
                2,
            ),
            "total_fillers": total_fillers,
            "top_weaknesses": [
                weakness for weakness, _ in weakness_counts.most_common(5)
            ],
            "missing_concepts": [
                concept for concept, _ in missing_concept_counts.most_common(10)
            ],
        }
