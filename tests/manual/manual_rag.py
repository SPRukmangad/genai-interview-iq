from llm.groq_provider import GroqProvider
from rag.chunker import TextChunker
from rag.context_builder import ContextBuilder
from rag.embeddings import EmbeddingModel
from rag.generator import Generator
from rag.loaders.document_loader import DocumentLoader
from rag.pipeline import RAGPipeline
from rag.reranker import Reranker
from rag.retrieval_pipeline import RetrievalPipeline
from rag.retriever import Retriever
from rag.vector_store import InMemoryVectorStore


def main():

    # Load documents
    loader = DocumentLoader()

    documents = loader.load_directory(
        directory_path="src/knowledge/documents",
    )

    # Chunk documents
    chunker = TextChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = chunker.chunk_documents(documents)

    # Create embedding model
    embedding_model = EmbeddingModel()

    # Create vector store
    vector_store = InMemoryVectorStore()

    # Generate embeddings and store chunks
    for chunk in chunks:
        embedding = embedding_model.embed_text(
            chunk["content"],
        )

        vector_store.add(
            document=chunk,
            embedding=embedding,
        )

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

    # Create LLM provider
    llm = GroqProvider()

    # Create generator
    generator = Generator(
        llm=llm,
    )

    # Create end-to-end RAG pipeline
    rag = RAGPipeline(
        retrieval_pipeline=retrieval_pipeline,
        context_builder=context_builder,
        generator=generator,
    )

    question = "How does similarity search work in RAG?"

    result = rag.answer(
        question=question,
        retrieval_top_k=5,
        rerank_top_k=3,
    )

    print("\n===== QUESTION =====\n")
    print(result["question"])

    print("\n===== ANSWER =====\n")
    print(result["answer"])

    print("\n===== RETRIEVED SOURCES =====\n")

    for source in result["sources"]:
        document = source["document"]

        print(
            f"{document['source']} | "
            f"Retrieval Score: {source['retrieval_score']:.4f} | "
            f"Rerank Score: {source['rerank_score']:.4f}"
        )


if __name__ == "__main__":
    main()
