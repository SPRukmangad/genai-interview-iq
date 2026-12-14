from rag.chunker import TextChunker
from rag.embeddings import EmbeddingModel
from rag.loaders.document_loader import DocumentLoader
from rag.vector_store import InMemoryVectorStore


def main():

    loader = DocumentLoader(documents_path="src/knowledge/documents")

    documents = loader.load_directory()

    chunker = TextChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = chunker.chunk_documents(documents)

    print(f"\nTotal chunks created: {len(chunks)}")

    embedding_model = EmbeddingModel()

    vector_store = InMemoryVectorStore()

    print("\nGenerating embeddings and storing chunks...")

    for chunk in chunks:
        embedding = embedding_model.embed_text(chunk["content"])

        vector_store.add(
            document=chunk,
            embedding=embedding,
        )

    print(f"Stored {len(vector_store.documents)} vectors.")

    query = "How does similarity search work in RAG?"

    query_embedding = embedding_model.embed_text(query)

    results = vector_store.search(
        query_embedding=query_embedding,
        top_k=3,
    )

    print("\n===== QUERY =====\n")

    print(query)

    print("\n===== TOP RESULTS =====\n")

    for index, result in enumerate(
        results,
        start=1,
    ):
        document = result["document"]

        print(f"Result {index}")

        print(f"Similarity Score: {result['score']:.4f}")

        print(f"Source: {document['source']}")

        print(f"Content:\n{document['content']}")

        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()
