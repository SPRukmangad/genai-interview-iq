from langchain_huggingface import HuggingFaceEmbeddings


class EmbeddingModel:
    """
    Generates embeddings using LangChain's
    HuggingFaceEmbeddings integration.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.model = HuggingFaceEmbeddings(
            model_name=model_name,
            encode_kwargs={
                "normalize_embeddings": True,
            },
        )

    def embed_text(
        self,
        text: str,
    ) -> list[float]:

        return self.model.embed_query(text)

    def embed_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        return self.model.embed_documents(texts)
