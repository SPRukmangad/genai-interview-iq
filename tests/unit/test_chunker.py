from rag.chunker import TextChunker


def test_chunk_text_returns_empty_list_for_empty_text():
    chunker = TextChunker()

    result = chunker.chunk_text("")

    assert result == []


def test_chunk_text_returns_empty_list_for_whitespace():
    chunker = TextChunker()

    result = chunker.chunk_text("   \n\t   ")

    assert result == []


def test_chunk_text_splits_large_text():
    chunker = TextChunker(
        chunk_size=100,
        chunk_overlap=20,
    )

    text = "This is a test sentence. " * 20

    chunks = chunker.chunk_text(text)

    assert len(chunks) > 1

    assert all(isinstance(chunk, str) for chunk in chunks)


def test_chunk_documents_creates_expected_structure():
    chunker = TextChunker(
        chunk_size=100,
        chunk_overlap=20,
    )

    documents = [
        {
            "source": "test.md",
            "document_type": "markdown",
            "content": "This is a test sentence. " * 20,
        }
    ]

    chunks = chunker.chunk_documents(documents)

    assert len(chunks) > 0

    first_chunk = chunks[0]

    assert "chunk_id" in first_chunk
    assert "source" in first_chunk
    assert "document_type" in first_chunk
    assert "content" in first_chunk

    assert first_chunk["source"] == "test.md"
    assert first_chunk["document_type"] == "markdown"


def test_chunk_documents_handles_empty_documents():
    chunker = TextChunker()

    documents = [
        {
            "source": "empty.md",
            "document_type": "markdown",
            "content": "",
        }
    ]

    chunks = chunker.chunk_documents(documents)

    assert chunks == []
