from rag.chunker import TextChunker
from rag.context_builder import ContextBuilder
from rag.embeddings import EmbeddingModel
from rag.generator import Generator
from rag.indexer import RAGIndexer
from rag.loaders.document_loader import DocumentLoader
from rag.pipeline import RAGPipeline
from rag.reranker import Reranker
from rag.retrieval_pipeline import RetrievalPipeline
from rag.retriever import Retriever
from rag.vector_store import InMemoryVectorStore


class FakeLLMProvider:
    def __init__(self):
        self.received_messages = None
        self.received_temperature = None

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
    ) -> str:
        self.received_messages = messages
        self.received_temperature = temperature

        return "Similarity search finds the most relevant document chunks."


def test_end_to_end_rag_pipeline(
    tmp_path,
):
    # -----------------------------
    # 1. Create test knowledge base
    # -----------------------------

    documents_dir = tmp_path / "documents"

    documents_dir.mkdir()

    document_file = documents_dir / "rag.md"

    document_file.write_text(
        """
        # Retrieval-Augmented Generation

        RAG combines information retrieval with
        large language models.

        ## Similarity Search

        Similarity search converts a user query into
        an embedding vector.

        The query embedding is compared against
        stored document embeddings.

        The most similar document chunks are retrieved
        and passed to the language model.
        """,
        encoding="utf-8",
    )

    # -----------------------------
    # 2. Build indexing pipeline
    # -----------------------------

    loader = DocumentLoader()

    chunker = TextChunker(
        chunk_size=200,
        chunk_overlap=50,
    )

    embedding_model = EmbeddingModel()

    vector_store = InMemoryVectorStore()

    indexer = RAGIndexer(
        loader=loader,
        chunker=chunker,
        embedding_model=embedding_model,
        vector_store=vector_store,
    )

    # -----------------------------
    # 3. Index documents
    # -----------------------------

    indexer.index_directory(
        str(documents_dir),
    )

    # -----------------------------
    # 4. Build retrieval pipeline
    # -----------------------------

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
    )

    reranker = Reranker()

    retrieval_pipeline = RetrievalPipeline(
        retriever=retriever,
        reranker=reranker,
    )

    # -----------------------------
    # 5. Build generation pipeline
    # -----------------------------

    context_builder = ContextBuilder()

    fake_llm = FakeLLMProvider()

    generator = Generator(
        llm=fake_llm,
    )

    rag_pipeline = RAGPipeline(
        retrieval_pipeline=retrieval_pipeline,
        context_builder=context_builder,
        generator=generator,
    )

    # -----------------------------
    # 6. Ask question
    # -----------------------------

    question = "How does similarity search work in RAG?"

    result = rag_pipeline.answer(
        question=question,
        retrieval_top_k=3,
        rerank_top_k=2,
    )

    # -----------------------------
    # 7. Validate final result
    # -----------------------------

    assert result["answer"] == (
        "Similarity search finds the most relevant document chunks."
    )

    assert len(result["sources"]) > 0

    assert fake_llm.received_messages is not None

    assert question in fake_llm.received_messages[1]["content"]

    assert "Similarity search" in (fake_llm.received_messages[1]["content"])
