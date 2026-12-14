from rag.chunker import TextChunker
from rag.embeddings import EmbeddingModel
from rag.indexer import RAGIndexer
from rag.loaders.document_loader import DocumentLoader
from rag.vector_store import InMemoryVectorStore


def test_indexing_pipeline_indexes_documents(
    tmp_path,
):
    documents_dir = tmp_path / "documents"

    documents_dir.mkdir()

    document_file = documents_dir / "rag.md"

    document_file.write_text(
        """
        Retrieval-Augmented Generation combines
        information retrieval with language models.

        Documents are split into chunks.

        Each chunk is converted into an embedding.

        The embeddings are stored in a vector database.
        """,
        encoding="utf-8",
    )

    loader = DocumentLoader()

    chunker = TextChunker(
        chunk_size=100,
        chunk_overlap=20,
    )

    embedding_model = EmbeddingModel()

    vector_store = InMemoryVectorStore()

    indexer = RAGIndexer(
        loader=loader,
        chunker=chunker,
        embedding_model=embedding_model,
        vector_store=vector_store,
    )

    indexer.index_directory(
        str(documents_dir),
    )

    assert len(vector_store.documents) > 0

    assert len(vector_store.documents) == len(
        vector_store.embeddings,
    )

    assert vector_store.documents[0]["source"] == "rag.md"
