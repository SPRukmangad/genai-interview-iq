from rag.chunker import TextChunker
from rag.embeddings import EmbeddingModel
from rag.indexer import RAGIndexer
from rag.loaders.document_loader import DocumentLoader
from rag.vector_store import InMemoryVectorStore


def main():

    loader = DocumentLoader()

    chunker = TextChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    embedding_model = EmbeddingModel()

    vector_store = InMemoryVectorStore()

    indexer = RAGIndexer(
        loader=loader,
        chunker=chunker,
        embedding_model=embedding_model,
        vector_store=vector_store,
    )

    total_chunks = indexer.index_directory("./src/knowledge/documents")

    print("\n===== INDEXING COMPLETE =====\n")

    print(f"Total chunks indexed: {total_chunks}")

    print(f"Total vectors stored: {len(vector_store.documents)}")


if __name__ == "__main__":
    main()
