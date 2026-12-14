from rag.loaders.document_loader import DocumentLoader


def main():

    loader = DocumentLoader()

    documents = loader.load_directory("./src/knowledge/documents")

    print("\n===== LOADED DOCUMENTS =====\n")

    for document in documents:
        print(f"Source: {document['source']}")

        print(f"Type: {document['document_type']}")

        print(f"Characters: {len(document['content'])}")

        print("\nPreview:")

        print(document["content"][:300])

        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()
