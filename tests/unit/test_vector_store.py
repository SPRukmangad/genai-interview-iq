from rag.vector_store import InMemoryVectorStore


def test_add_stores_document_and_embedding():
    vector_store = InMemoryVectorStore()

    document = {
        "source": "test.md",
        "content": "Test document",
    }

    embedding = [1.0, 0.0, 0.0]

    vector_store.add(
        document=document,
        embedding=embedding,
    )

    assert len(vector_store.documents) == 1
    assert len(vector_store.embeddings) == 1

    assert vector_store.documents[0] == document


def test_cosine_similarity_identical_vectors():
    vector_a = [1.0, 0.0, 0.0]
    vector_b = [1.0, 0.0, 0.0]

    similarity = InMemoryVectorStore.cosine_similarity(
        vector_a,
        vector_b,
    )

    assert similarity == 1.0


def test_cosine_similarity_orthogonal_vectors():
    vector_a = [1.0, 0.0]
    vector_b = [0.0, 1.0]

    similarity = InMemoryVectorStore.cosine_similarity(
        vector_a,
        vector_b,
    )

    assert similarity == 0.0


def test_cosine_similarity_opposite_vectors():
    vector_a = [1.0, 0.0]
    vector_b = [-1.0, 0.0]

    similarity = InMemoryVectorStore.cosine_similarity(
        vector_a,
        vector_b,
    )

    assert similarity == -1.0


def test_cosine_similarity_zero_vector_returns_zero():
    vector_a = [0.0, 0.0]
    vector_b = [1.0, 0.0]

    similarity = InMemoryVectorStore.cosine_similarity(
        vector_a,
        vector_b,
    )

    assert similarity == 0.0


def test_search_returns_results_sorted_by_similarity():
    vector_store = InMemoryVectorStore()

    vector_store.add(
        document={
            "source": "document_1.md",
            "content": "Document one",
        },
        embedding=[1.0, 0.0],
    )

    vector_store.add(
        document={
            "source": "document_2.md",
            "content": "Document two",
        },
        embedding=[0.0, 1.0],
    )

    vector_store.add(
        document={
            "source": "document_3.md",
            "content": "Document three",
        },
        embedding=[0.8, 0.2],
    )

    query_embedding = [1.0, 0.0]

    results = vector_store.search(
        query_embedding=query_embedding,
        top_k=3,
    )

    assert len(results) == 3

    assert results[0]["document"]["source"] == "document_1.md"

    assert results[1]["document"]["source"] == "document_3.md"

    assert results[2]["document"]["source"] == "document_2.md"


def test_search_respects_top_k():
    vector_store = InMemoryVectorStore()

    vector_store.add(
        document={
            "source": "document_1.md",
            "content": "Document one",
        },
        embedding=[1.0, 0.0],
    )

    vector_store.add(
        document={
            "source": "document_2.md",
            "content": "Document two",
        },
        embedding=[0.0, 1.0],
    )

    results = vector_store.search(
        query_embedding=[1.0, 0.0],
        top_k=1,
    )

    assert len(results) == 1

    assert results[0]["document"]["source"] == "document_1.md"
