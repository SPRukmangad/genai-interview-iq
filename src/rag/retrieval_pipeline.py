from rag.reranker import Reranker
from rag.retriever import Retriever


class RetrievalPipeline:
    """
    Two-stage retrieval pipeline.

    Stage 1:
    Retrieve candidate documents.

    Stage 2:
    Rerank candidates for better relevance.
    """

    def __init__(
        self,
        retriever: Retriever,
        reranker: Reranker,
    ):
        self.retriever = retriever
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        retrieval_top_k: int = 5,
        rerank_top_k: int = 3,
    ) -> list[dict]:

        retrieved_results = self.retriever.retrieve(
            query=query,
            top_k=retrieval_top_k,
        )

        reranked_results = self.reranker.rerank(
            query=query,
            results=retrieved_results,
            top_k=rerank_top_k,
        )

        return reranked_results
