from memory.base import BaseMemory


class InMemorySessionMemory(BaseMemory):
    """
    Stores interview session data in application memory.
    Data is lost when the application stops.
    """

    def __init__(self):
        self.history = []

    def add_interaction(self, interaction: dict):
        self.history.append(interaction)

    def get_history(self) -> list[dict]:
        return self.history

    def clear(self):
        self.history = []

    def get_session_summary(self) -> dict:

        if not self.history:
            return {
                "total_questions": 0,
                "average_relevance_score": 0,
                "total_fillers": 0,
            }

        relevance_scores = []
        total_fillers = 0

        for interaction in self.history:
            evaluation = interaction["evaluation"]

            tool_results = evaluation["tool_results"]

            relevance_score = tool_results["relevance_analysis"]["score"]

            filler_count = tool_results["filler_analysis"]["total_fillers"]

            relevance_scores.append(relevance_score)
            total_fillers += filler_count

        average_relevance_score = sum(relevance_scores) / len(relevance_scores)

        return {
            "total_questions": len(self.history),
            "average_relevance_score": round(
                average_relevance_score,
                2,
            ),
            "total_fillers": total_fillers,
        }
