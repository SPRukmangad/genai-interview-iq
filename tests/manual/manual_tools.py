from tools.filler_detector import detect_filler_words
from tools.relevance_scorer import score_relevance
from tools.star_checker import check_star_structure

question = """
Explain how RAG works.
"""


answer = """
Basically, RAG combines retrieval and generation.

First, relevant documents are retrieved from a vector database
using embeddings and similarity search.

Then the retrieved context is passed to the LLM so it can
generate a more grounded answer.
"""


expected_concepts = [
    "retrieval",
    "generation",
    "embeddings",
    "vector database",
    "similarity search",
    "context",
    "LLM",
]


print("\n--- FILLER WORD DETECTION ---")
print(detect_filler_words(answer))


print("\n--- STAR STRUCTURE CHECK ---")
print(check_star_structure(answer))


print("\n--- RELEVANCE SCORE ---")
print(
    score_relevance(
        question=question,
        answer=answer,
        expected_concepts=expected_concepts,
    )
)
