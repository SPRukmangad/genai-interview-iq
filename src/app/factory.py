from config.settings import settings
from llm.factory import create_llm_provider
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


def create_rag_application() -> tuple[RAGPipeline, RAGIndexer]:
    """
    Creates and wires together all components
    required for the RAG application.

    Returns:
        A tuple containing:

        - RAGPipeline for answering questions.
        - RAGIndexer for indexing documents.
    """

    # -----------------------------------
    # Core infrastructure
    # -----------------------------------

    embedding_model = EmbeddingModel()

    vector_store = InMemoryVectorStore()

    # -----------------------------------
    # Indexing pipeline
    # -----------------------------------

    document_loader = DocumentLoader()

    chunker = TextChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    indexer = RAGIndexer(
        loader=document_loader,
        chunker=chunker,
        embedding_model=embedding_model,
        vector_store=vector_store,
    )

    # -----------------------------------
    # Retrieval pipeline
    # -----------------------------------

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
    )

    reranker = Reranker(
        model_name=settings.reranker_model,
    )

    retrieval_pipeline = RetrievalPipeline(
        retriever=retriever,
        reranker=reranker,
    )

    # -----------------------------------
    # Context construction
    # -----------------------------------

    context_builder = ContextBuilder(
        max_context_characters=(settings.max_context_characters),
    )

    # -----------------------------------
    # Generation
    # -----------------------------------

    llm_provider = create_llm_provider()

    generator = Generator(
        llm=llm_provider,
    )

    # -----------------------------------
    # Complete RAG pipeline
    # -----------------------------------

    rag_pipeline = RAGPipeline(
        retrieval_pipeline=retrieval_pipeline,
        context_builder=context_builder,
        generator=generator,
    )

    return rag_pipeline, indexer
