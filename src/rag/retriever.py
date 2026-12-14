from rag.embeddings import EmbeddingModel
from rag.vector_store import InMemoryVectorStore


class Retriever:
    """
    Retrieves the most relevant document chunks
    for a user query.
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: InMemoryVectorStore,
    ):
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[dict]:

        # 1. Convert query into embedding
        query_embedding = self.embedding_model.embed_text(query)

        # 2. Search vector store
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
        )

        # 3. Return most relevant results
        return results
