from rag.chunker import TextChunker
from rag.embeddings import EmbeddingModel
from rag.indexer import RAGIndexer
from rag.loaders.document_loader import DocumentLoader
from rag.reranker import Reranker
from rag.retriever import Retriever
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

    indexer.index_directory("./src/knowledge/documents")

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
    )

    reranker = Reranker()

    query = "How does similarity search work in RAG?"

    print("\n===== QUERY =====\n")
    print(query)

    retrieved_results = retriever.retrieve(
        query=query,
        top_k=5,
    )

    print("\n===== BEFORE RERANKING =====\n")

    for index, result in enumerate(
        retrieved_results,
        start=1,
    ):
        print(f"Result {index}")
        print(f"Vector Score: {result['score']:.4f}")
        print(result["document"]["content"][:200])
        print()

    reranked_results = reranker.rerank(
        query=query,
        results=retrieved_results,
        top_k=3,
    )

    print("\n===== AFTER RERANKING =====\n")

    for index, result in enumerate(
        reranked_results,
        start=1,
    ):
        print(f"Result {index}")
        print(f"Reranker Score: {result['score']:.4f}")
        print(result["document"]["content"][:300])
        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()
