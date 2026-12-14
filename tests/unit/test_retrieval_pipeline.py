from rag.retrieval_pipeline import RetrievalPipeline


class FakeRetriever:
    def __init__(self):
        self.received_query = None
        self.received_top_k = None

    def retrieve(
        self,
        query: str,
        top_k: int,
    ) -> list[dict]:

        self.received_query = query
        self.received_top_k = top_k

        return [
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
                    "content": "Vector databases perform similarity search.",
                },
                "score": 0.7,
            },
        ]


class FakeReranker:
    def __init__(self):
        self.received_query = None
        self.received_results = None
        self.received_top_k = None

    def rerank(
        self,
        query: str,
        results: list[dict],
        top_k: int,
    ) -> list[dict]:

        self.received_query = query
        self.received_results = results
        self.received_top_k = top_k

        return [
            {
                "document": {
                    "source": "vector.md",
                    "content": "Vector databases perform similarity search.",
                },
                "retrieval_score": 0.7,
                "rerank_score": 0.9,
            }
        ]


def test_retrieve_calls_retriever_with_correct_query_and_top_k():
    retriever = FakeRetriever()
    reranker = FakeReranker()

    pipeline = RetrievalPipeline(
        retriever=retriever,
        reranker=reranker,
    )

    pipeline.retrieve(
        query="How does RAG work?",
        retrieval_top_k=5,
    )

    assert retriever.received_query == "How does RAG work?"
    assert retriever.received_top_k == 5


def test_retrieve_passes_retrieved_results_to_reranker():
    retriever = FakeRetriever()
    reranker = FakeReranker()

    pipeline = RetrievalPipeline(
        retriever=retriever,
        reranker=reranker,
    )

    pipeline.retrieve(
        query="How does RAG work?",
    )

    expected_results = [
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
                "content": "Vector databases perform similarity search.",
            },
            "score": 0.7,
        },
    ]

    assert reranker.received_results == expected_results


def test_retrieve_calls_reranker_with_correct_query_and_top_k():
    retriever = FakeRetriever()
    reranker = FakeReranker()

    pipeline = RetrievalPipeline(
        retriever=retriever,
        reranker=reranker,
    )

    pipeline.retrieve(
        query="How does RAG work?",
        rerank_top_k=2,
    )

    assert reranker.received_query == "How does RAG work?"
    assert reranker.received_top_k == 2


def test_retrieve_returns_reranked_results():
    retriever = FakeRetriever()
    reranker = FakeReranker()

    pipeline = RetrievalPipeline(
        retriever=retriever,
        reranker=reranker,
    )

    results = pipeline.retrieve(
        query="How does RAG work?",
    )

    expected_results = [
        {
            "document": {
                "source": "vector.md",
                "content": "Vector databases perform similarity search.",
            },
            "retrieval_score": 0.7,
            "rerank_score": 0.9,
        }
    ]

    assert results == expected_results


def test_retrieve_uses_default_top_k_values():
    retriever = FakeRetriever()
    reranker = FakeReranker()

    pipeline = RetrievalPipeline(
        retriever=retriever,
        reranker=reranker,
    )

    pipeline.retrieve(
        query="How does RAG work?",
    )

    assert retriever.received_top_k == 5
    assert reranker.received_top_k == 3
