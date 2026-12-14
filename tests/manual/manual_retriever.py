from rag.chunker import TextChunker
from rag.embeddings import EmbeddingModel
from rag.indexer import RAGIndexer
from rag.loaders.document_loader import DocumentLoader
from rag.retriever import Retriever
from rag.vector_store import InMemoryVectorStore


def main():

    # Create components
    loader = DocumentLoader()

    chunker = TextChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    embedding_model = EmbeddingModel()

    vector_store = InMemoryVectorStore()

    # Index documents
    indexer = RAGIndexer(
        loader=loader,
        chunker=chunker,
        embedding_model=embedding_model,
        vector_store=vector_store,
    )

    indexer.index_directory("./src/knowledge/documents")

    # Create retriever
    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
    )

    # Test query
    query = "How does similarity search work in RAG?"

    results = retriever.retrieve(
        query=query,
        top_k=3,
    )

    print("\n===== QUERY =====\n")

    print(query)

    print("\n===== RETRIEVED RESULTS =====\n")

    for index, result in enumerate(
        results,
        start=1,
    ):
        print(f"Result {index}")

        print(f"Similarity Score: {result['score']:.4f}")

        print(f"Source: {result['document']['source']}")

        print("Content:")

        print(result["document"]["content"])

        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()
