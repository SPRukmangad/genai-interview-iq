from rag.context_builder import ContextBuilder
from rag.generator import Generator
from rag.retrieval_pipeline import RetrievalPipeline


class RAGPipeline:
    """
    End-to-end RAG pipeline.

    Flow:
    Question
        ↓
    Retrieve
        ↓
    Rerank
        ↓
    Build Context
        ↓
    Generate Answer
    """

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        context_builder: ContextBuilder,
        generator: Generator,
    ):
        self.retrieval_pipeline = retrieval_pipeline
        self.context_builder = context_builder
        self.generator = generator

    def answer(
        self,
        question: str,
        retrieval_top_k: int = 5,
        rerank_top_k: int = 3,
    ) -> dict:

        results = self.retrieval_pipeline.retrieve(
            query=question,
            retrieval_top_k=retrieval_top_k,
            rerank_top_k=rerank_top_k,
        )

        context = self.context_builder.build_context(
            results=results,
        )

        answer = self.generator.generate(
            question=question,
            context=context,
        )

        return {
            "question": question,
            "context": context,
            "answer": answer,
            "sources": results,
        }
