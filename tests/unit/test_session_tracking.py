from evaluation.concept_tracker import ConceptTracker
from evaluation.performance_analyzer import PerformanceAnalyzer
from memory.session_memory import InMemorySessionMemory


def make_interaction(overall, weaknesses, missing, fillers, relevance):
    return {
        "question": "Q",
        "answer": "A",
        "evaluation": {
            "tool_results": {
                "filler_analysis": {"total_fillers": fillers},
                "relevance_analysis": {"score": relevance},
            },
            "llm_evaluation": {
                "scores": {
                    "technical_accuracy": overall,
                    "concept_coverage": overall,
                    "depth": overall,
                    "communication": overall,
                    "overall_score": overall,
                },
                "weaknesses": weaknesses,
                "missing_concepts": missing,
            },
        },
    }


def test_session_memory_stores_and_clears_history():
    memory = InMemorySessionMemory()

    memory.add_interaction(make_interaction(50, [], [], 0, 50))

    assert len(memory.get_history()) == 1

    memory.clear()

    assert memory.get_history() == []


def test_session_summary_averages_relevance_and_sums_fillers():
    memory = InMemorySessionMemory()

    memory.add_interaction(make_interaction(50, [], [], 2, 40))
    memory.add_interaction(make_interaction(70, [], [], 1, 80))

    summary = memory.get_session_summary()

    assert summary["total_questions"] == 2
    assert summary["average_relevance_score"] == 60
    assert summary["total_fillers"] == 3


def test_analyzer_empty_session():
    analyzer = PerformanceAnalyzer(InMemorySessionMemory())

    result = analyzer.analyze()

    assert result["total_questions"] == 0
    assert result["top_weaknesses"] == []
    assert result["missing_concepts"] == []


def test_analyzer_averages_scores_and_ranks_repeated_weak_topics():
    memory = InMemorySessionMemory()

    memory.add_interaction(make_interaction(40, ["no depth"], ["reranking"], 1, 50))
    memory.add_interaction(make_interaction(60, ["no depth"], ["reranking", "chunking"], 0, 50))

    result = PerformanceAnalyzer(memory).analyze()

    assert result["average_overall_score"] == 50
    assert result["top_weaknesses"][0] == "no depth"
    assert result["missing_concepts"][0] == "reranking"
    assert result["total_fillers"] == 1


def test_concept_tracker_normalizes_and_deduplicates():
    tracker = ConceptTracker()

    tracker.add_concepts(["Chunking", " chunking ", "Embeddings"])

    assert tracker.get_tested_concepts() == ["chunking", "embeddings"]
