from rag.pipeline import RAGPipeline


class FakeRetrievalPipeline:
    def __init__(self):
        self.received_query = None
        self.received_retrieval_top_k = None
        self.received_rerank_top_k = None

        self.results = [
            {
                "document": {
                    "source": "rag.md",
                    "content": "RAG combines retrieval and generation.",
                },
                "retrieval_score": 0.95,
                "rerank_score": 3.2,
            }
        ]

    def retrieve(
        self,
        query: str,
        retrieval_top_k: int,
        rerank_top_k: int,
    ) -> list[dict]:

        self.received_query = query
        self.received_retrieval_top_k = retrieval_top_k
        self.received_rerank_top_k = rerank_top_k

        return self.results


class FakeContextBuilder:
    def __init__(self):
        self.received_results = None

        self.context = "[Source 1: rag.md]\nRAG combines retrieval and generation."

    def build_context(
        self,
        results: list[dict],
    ) -> str:

        self.received_results = results

        return self.context


class FakeGenerator:
    def __init__(self):
        self.received_question = None
        self.received_context = None

        self.answer = "RAG retrieves information before generating an answer."

    def generate(
        self,
        question: str,
        context: str,
    ) -> str:

        self.received_question = question
        self.received_context = context

        return self.answer


def create_rag_pipeline():

    retrieval_pipeline = FakeRetrievalPipeline()

    context_builder = FakeContextBuilder()

    generator = FakeGenerator()

    rag_pipeline = RAGPipeline(
        retrieval_pipeline=retrieval_pipeline,
        context_builder=context_builder,
        generator=generator,
    )

    return (
        rag_pipeline,
        retrieval_pipeline,
        context_builder,
        generator,
    )


def test_answer_calls_retrieval_pipeline_with_correct_values():

    (
        rag_pipeline,
        retrieval_pipeline,
        _,
        _,
    ) = create_rag_pipeline()

    question = "What is RAG?"

    rag_pipeline.answer(
        question=question,
        retrieval_top_k=10,
        rerank_top_k=4,
    )

    assert retrieval_pipeline.received_query == question

    assert retrieval_pipeline.received_retrieval_top_k == 10

    assert retrieval_pipeline.received_rerank_top_k == 4


def test_answer_passes_results_to_context_builder():

    (
        rag_pipeline,
        retrieval_pipeline,
        context_builder,
        _,
    ) = create_rag_pipeline()

    rag_pipeline.answer(
        question="What is RAG?",
    )

    assert context_builder.received_results == retrieval_pipeline.results


def test_answer_passes_question_and_context_to_generator():

    (
        rag_pipeline,
        _,
        context_builder,
        generator,
    ) = create_rag_pipeline()

    question = "How does RAG work?"

    rag_pipeline.answer(
        question=question,
    )

    assert generator.received_question == question

    assert generator.received_context == context_builder.context


def test_answer_returns_expected_structure():

    (
        rag_pipeline,
        retrieval_pipeline,
        _,
        generator,
    ) = create_rag_pipeline()

    question = "What is RAG?"

    result = rag_pipeline.answer(
        question=question,
    )

    assert result["question"] == question

    assert result["answer"] == generator.answer

    assert result["sources"] == retrieval_pipeline.results


def test_answer_uses_default_top_k_values():

    (
        rag_pipeline,
        retrieval_pipeline,
        _,
        _,
    ) = create_rag_pipeline()

    rag_pipeline.answer(
        question="Test question",
    )

    assert retrieval_pipeline.received_retrieval_top_k == 5

    assert retrieval_pipeline.received_rerank_top_k == 3
