import json
from pathlib import Path

import numpy as np


class InMemoryVectorStore:
    """
    Stores document embeddings and performs
    cosine similarity search.
    """

    def __init__(self):
        self.documents = []
        self.embeddings = []

    def save(self, directory: str):
        """
        Persist the store to disk so large knowledge bases
        don't need to be re-embedded on every start.
        """

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)

        np.save(path / "embeddings.npy", np.array(self.embeddings))

        (path / "documents.json").write_text(
            json.dumps(self.documents, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: str) -> "InMemoryVectorStore":

        path = Path(directory)

        store = cls()
        store.documents = json.loads((path / "documents.json").read_text(encoding="utf-8"))
        store.embeddings = list(np.load(path / "embeddings.npy"))

        return store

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

        if not self.documents:
            return []

        # One matrix multiplication instead of a Python loop:
        # (n_chunks x dim) @ (dim,) -> n_chunks similarity scores
        matrix = np.vstack(self.embeddings)
        query_vector = np.array(query_embedding)

        norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vector)
        norms[norms == 0] = 1.0

        similarities = (matrix @ query_vector) / norms

        best = np.argsort(-similarities)[:top_k]

        return [
            {"document": self.documents[i], "score": float(similarities[i])}
            for i in best
        ]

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
