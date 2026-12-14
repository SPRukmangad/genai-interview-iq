from rag.chunker import TextChunker
from rag.embeddings import EmbeddingModel
from rag.indexer import RAGIndexer
from rag.loaders.document_loader import DocumentLoader
from rag.reranker import Reranker
from rag.retrieval_pipeline import RetrievalPipeline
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

    # Create reranker
    reranker = Reranker()

    # Create retrieval pipeline
    retrieval_pipeline = RetrievalPipeline(
        retriever=retriever,
        reranker=reranker,
    )

    query = "How does similarity search work in RAG?"

    results = retrieval_pipeline.retrieve(
        query=query,
        retrieval_top_k=5,
        rerank_top_k=3,
    )

    print("\n===== QUERY =====\n")

    print(query)

    print("\n===== FINAL RESULTS =====\n")

    for index, result in enumerate(
        results,
        start=1,
    ):
        document = result["document"]

        print(f"Result {index}")

        print(f"Retrieval Score: {result['retrieval_score']:.4f}")

        print(f"Reranker Score: {result['rerank_score']:.4f}")

        print(f"Source: {document['source']}")

        print("Content:")

        print(document["content"][:500])

        print("\n" + "-" * 60)


if __name__ == "__main__":
    main()
