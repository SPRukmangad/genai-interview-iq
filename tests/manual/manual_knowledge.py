from rag.chunker import TextChunker
from rag.loaders.document_loader import DocumentLoader


def main():

    loader = DocumentLoader(documents_path="src/knowledge/documents")

    documents = loader.load_documents()

    print("\n===== DOCUMENTS =====\n")

    for document in documents:
        print(f"Source: {document['source']}")
        print(f"Characters: {len(document['content'])}")
        print()

    chunker = TextChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = chunker.chunk_documents(documents)

    print("\n===== CHUNKS =====\n")

    print(f"Total chunks: {len(chunks)}\n")

    for chunk in chunks[:5]:
        print(f"Chunk ID: {chunk['chunk_id']}")

        print(f"Source: {chunk['source']}")

        print(f"Content:\n{chunk['content']}")

        print("\n" + "-" * 50 + "\n")


if __name__ == "__main__":
    main()
