from app.factory import create_rag_application


def main():

    # -----------------------------------
    # Create application components
    # -----------------------------------

    rag_pipeline, indexer = create_rag_application()

    # -----------------------------------
    # Index knowledge base
    # -----------------------------------

    documents_path = "src/knowledge/documents"

    print("\n===== INDEXING DOCUMENTS =====\n")

    indexer.index_directory(
        documents_path,
    )

    # -----------------------------------
    # Ask question
    # -----------------------------------

    question = "How does similarity search work in RAG?"

    print("\n===== QUESTION =====\n")

    print(question)

    print("\n===== GENERATING ANSWER =====\n")

    result = rag_pipeline.answer(
        question=question,
    )

    # -----------------------------------
    # Print answer
    # -----------------------------------

    print("Answer:\n")

    print(result["answer"])

    # -----------------------------------
    # Print sources
    # -----------------------------------

    print("\n===== SOURCES =====\n")

    for index, source in enumerate(
        result["sources"],
        start=1,
    ):
        document = source["document"]

        print(f"Source {index}")

        print(f"Retrieval Score: {source['retrieval_score']:.4f}")

        print(f"Rerank Score: {source['rerank_score']:.4f}")

        print(f"Document Source: {document['source']}")

        print(f"Content:\n{document['content']}")

        print("\n" + "-" * 60 + "\n")

    # -----------------------------------
    # Print context
    # -----------------------------------

    print("\n===== CONTEXT SENT TO LLM =====\n")

    print(result["context"])


if __name__ == "__main__":
    main()
