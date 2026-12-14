from rag.embeddings import EmbeddingModel


def main():

    embedding_model = EmbeddingModel()

    text = "Explain how Retrieval-Augmented Generation works."

    embedding = embedding_model.embed_text(text)

    print("\n===== EMBEDDING TEST =====\n")

    print(f"Text:\n{text}\n")

    print(f"Embedding dimensions: {len(embedding)}")

    print(f"\nFirst 10 values:\n{embedding[:10]}")


if __name__ == "__main__":
    main()
