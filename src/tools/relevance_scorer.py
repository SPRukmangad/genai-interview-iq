def score_relevance(
    question: str,
    answer: str,
    expected_concepts: list[str],
) -> dict:
    """
    Score how relevant an answer is based on
    expected concepts appearing in the answer.
    """

    answer_lower = answer.lower()

    matched_concepts = []
    missing_concepts = []

    for concept in expected_concepts:
        if concept.lower() in answer_lower:
            matched_concepts.append(concept)
        else:
            missing_concepts.append(concept)

    if not expected_concepts:
        score = 0
    else:
        score = (len(matched_concepts) / len(expected_concepts)) * 100

    return {
        "question": question,
        "score": round(score, 2),
        "matched_concepts": matched_concepts,
        "missing_concepts": missing_concepts,
    }
