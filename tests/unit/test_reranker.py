from rag.reranker import Reranker


class FakeCrossEncoder:
    def __init__(self):
        self.received_pairs = None

    def predict(
        self,
        pairs: list[tuple[str, str]],
    ) -> list[float]:

        self.received_pairs = pairs

        return [
            0.2,
            0.9,
            0.5,
        ]


def create_reranker_with_fake_model() -> tuple[Reranker, FakeCrossEncoder]:
    reranker = Reranker.__new__(Reranker)

    fake_model = FakeCrossEncoder()

    reranker.model = fake_model

    return reranker, fake_model


def test_rerank_returns_empty_list_for_empty_results():
    reranker, _ = create_reranker_with_fake_model()

    results = reranker.rerank(
        query="What is RAG?",
        results=[],
    )

    assert results == []


def test_rerank_creates_correct_query_document_pairs():
    reranker, fake_model = create_reranker_with_fake_model()

    results = [
        {
            "document": {
                "source": "rag.md",
                "content": "RAG combines retrieval and generation.",
            },
            "score": 0.8,
        },
        {
            "document": {
                "source": "vector.md",
                "content": "Vector databases store embeddings.",
            },
            "score": 0.7,
        },
        {
            "document": {
                "source": "llm.md",
                "content": "LLMs generate text.",
            },
            "score": 0.6,
        },
    ]

    reranker.rerank(
        query="What is RAG?",
        results=results,
    )

    expected_pairs = [
        (
            "What is RAG?",
            "RAG combines retrieval and generation.",
        ),
        (
            "What is RAG?",
            "Vector databases store embeddings.",
        ),
        (
            "What is RAG?",
            "LLMs generate text.",
        ),
    ]

    assert fake_model.received_pairs == expected_pairs


def test_rerank_preserves_retrieval_score_and_adds_rerank_score():
    reranker, _ = create_reranker_with_fake_model()

    results = [
        {
            "document": {
                "source": "rag.md",
                "content": "RAG combines retrieval and generation.",
            },
            "score": 0.8,
        },
        {
            "document": {
                "source": "vector.md",
                "content": "Vector databases store embeddings.",
            },
            "score": 0.7,
        },
        {
            "document": {
                "source": "llm.md",
                "content": "LLMs generate text.",
            },
            "score": 0.6,
        },
    ]

    reranked_results = reranker.rerank(
        query="What is RAG?",
        results=results,
        top_k=3,
    )

    for result in reranked_results:
        assert "document" in result
        assert "retrieval_score" in result
        assert "rerank_score" in result


def test_rerank_sorts_results_by_rerank_score():
    reranker, _ = create_reranker_with_fake_model()

    results = [
        {
            "document": {
                "source": "document_1.md",
                "content": "First document",
            },
            "score": 0.8,
        },
        {
            "document": {
                "source": "document_2.md",
                "content": "Second document",
            },
            "score": 0.7,
        },
        {
            "document": {
                "source": "document_3.md",
                "content": "Third document",
            },
            "score": 0.6,
        },
    ]

    reranked_results = reranker.rerank(
        query="Test query",
        results=results,
        top_k=3,
    )

    assert reranked_results[0]["document"]["source"] == "document_2.md"
    assert reranked_results[1]["document"]["source"] == "document_3.md"
    assert reranked_results[2]["document"]["source"] == "document_1.md"

    assert reranked_results[0]["rerank_score"] == 0.9
    assert reranked_results[1]["rerank_score"] == 0.5
    assert reranked_results[2]["rerank_score"] == 0.2


def test_rerank_respects_top_k():
    reranker, _ = create_reranker_with_fake_model()

    results = [
        {
            "document": {
                "source": "document_1.md",
                "content": "First document",
            },
            "score": 0.8,
        },
        {
            "document": {
                "source": "document_2.md",
                "content": "Second document",
            },
            "score": 0.7,
        },
        {
            "document": {
                "source": "document_3.md",
                "content": "Third document",
            },
            "score": 0.6,
        },
    ]

    reranked_results = reranker.rerank(
        query="Test query",
        results=results,
        top_k=2,
    )

    assert len(reranked_results) == 2

    assert reranked_results[0]["document"]["source"] == "document_2.md"
    assert reranked_results[1]["document"]["source"] == "document_3.md"
