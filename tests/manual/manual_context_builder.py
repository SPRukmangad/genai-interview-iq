from rag.chunker import TextChunker
from rag.context_builder import ContextBuilder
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

    # Create context builder
    context_builder = ContextBuilder(
        max_context_characters=4000,
    )

    query = "How does similarity search work in RAG?"

    # Retrieve and rerank documents
    results = retrieval_pipeline.retrieve(
        query=query,
        retrieval_top_k=5,
        rerank_top_k=3,
    )

    # Build final context
    context = context_builder.build_context(results)

    print("\n===== QUERY =====\n")

    print(query)

    print("\n===== BUILT CONTEXT =====\n")

    print(context)

    print(f"\nContext characters: {len(context)}")


if __name__ == "__main__":
    main()
