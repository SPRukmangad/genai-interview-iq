from tools.filler_detector import detect_filler_words
from tools.relevance_scorer import score_relevance
from tools.star_checker import check_star_structure


# -------------------------
# Filler word detector
# -------------------------


def test_detects_and_counts_filler_words():
    result = detect_filler_words("Um, basically RAG is, like, basically retrieval.")

    assert result["filler_words"] == {"um": 1, "like": 1, "basically": 2}
    assert result["total_fillers"] == 4


def test_filler_detection_uses_whole_words_only():
    # "likely" and "umbrella" must not count as "like" / "um"
    result = detect_filler_words("It is likely an umbrella term.")

    assert result["total_fillers"] == 0


def test_detects_multi_word_filler():
    result = detect_filler_words("You know, embeddings are vectors.")

    assert result["filler_words"] == {"you know": 1}


# -------------------------
# Relevance scorer
# -------------------------


def test_relevance_score_is_percentage_of_matched_concepts():
    result = score_relevance(
        question="What is RAG?",
        answer="RAG uses Retrieval and an LLM for generation.",
        expected_concepts=["retrieval", "generation", "embeddings", "chunking"],
    )

    assert result["score"] == 50.0
    assert result["matched_concepts"] == ["retrieval", "generation"]
    assert result["missing_concepts"] == ["embeddings", "chunking"]


def test_relevance_score_is_zero_without_expected_concepts():
    result = score_relevance(
        question="What is RAG?",
        answer="Anything.",
        expected_concepts=[],
    )

    assert result["score"] == 0


# -------------------------
# STAR checker
# -------------------------


def test_complete_star_answer():
    answer = (
        "On a project our crash triage was slow. "
        "My task was to automate it. "
        "I built an LLM pipeline over the crash logs. "
        "It reduced manual effort by 40%."
    )

    result = check_star_structure(answer)

    assert result["star_complete"] is True
    assert result["missing"] == []


def test_star_answer_missing_result():
    answer = "On a project my task was to automate triage, so I built a pipeline."

    result = check_star_structure(answer)

    assert result["star_complete"] is False
    assert result["missing"] == ["result"]
