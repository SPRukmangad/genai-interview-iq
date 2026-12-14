import numpy as np


class InMemoryVectorStore:
    """
    Stores document embeddings and performs
    cosine similarity search.
    """

    def __init__(self):
        self.documents = []
        self.embeddings = []

    def add(
        self,
        document: dict,
        embedding: list[float],
    ):

        self.documents.append(document)

        self.embeddings.append(np.array(embedding))

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 3,
    ) -> list[dict]:

        query_vector = np.array(query_embedding)

        results = []

        for document, embedding in zip(
            self.documents,
            self.embeddings,
        ):
            similarity = self.cosine_similarity(
                query_vector,
                embedding,
            )

            results.append(
                {
                    "document": document,
                    "score": float(similarity),
                }
            )

        results.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        return results[:top_k]

    @staticmethod
    def cosine_similarity(
        vector_a: np.ndarray,
        vector_b: np.ndarray,
    ) -> float:

        dot_product = np.dot(
            vector_a,
            vector_b,
        )

        norm_a = np.linalg.norm(vector_a)

        norm_b = np.linalg.norm(vector_b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot_product / (norm_a * norm_b)
