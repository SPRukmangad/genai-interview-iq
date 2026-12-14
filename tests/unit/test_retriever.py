from rag.retriever import Retriever


class FakeEmbeddingModel:
    def __init__(self):
        self.received_text = None

    def embed_text(
        self,
        text: str,
    ) -> list[float]:

        self.received_text = text

        return [0.1, 0.2, 0.3]


class FakeVectorStore:
    def __init__(self):
        self.received_embedding = None
        self.received_top_k = None

    def search(
        self,
        query_embedding: list[float],
        top_k: int,
    ) -> list[dict]:

        self.received_embedding = query_embedding
        self.received_top_k = top_k

        return [
            {
                "document": {
                    "source": "rag.md",
                    "content": "Similarity search compares embeddings.",
                },
                "score": 0.95,
            }
        ]


def test_retrieve_embeds_query_and_searches_vector_store():
    embedding_model = FakeEmbeddingModel()

    vector_store = FakeVectorStore()

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
    )

    query = "How does similarity search work?"

    results = retriever.retrieve(
        query=query,
        top_k=5,
    )

    assert embedding_model.received_text == query

    assert vector_store.received_embedding == [
        0.1,
        0.2,
        0.3,
    ]

    assert vector_store.received_top_k == 5

    assert len(results) == 1

    assert results[0]["score"] == 0.95


def test_retrieve_uses_default_top_k():
    embedding_model = FakeEmbeddingModel()

    vector_store = FakeVectorStore()

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
    )

    retriever.retrieve(
        query="Test query",
    )

    assert vector_store.received_top_k == 3


def test_retrieve_returns_vector_store_results():
    embedding_model = FakeEmbeddingModel()

    vector_store = FakeVectorStore()

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
    )

    results = retriever.retrieve(
        query="Test query",
    )

    expected_results = [
        {
            "document": {
                "source": "rag.md",
                "content": "Similarity search compares embeddings.",
            },
            "score": 0.95,
        }
    ]

    assert results == expected_results
