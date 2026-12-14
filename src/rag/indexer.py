from rag.chunker import TextChunker
from rag.embeddings import EmbeddingModel
from rag.loaders.document_loader import DocumentLoader
from rag.vector_store import InMemoryVectorStore


class RAGIndexer:
    """
    Handles the complete RAG document indexing pipeline.

    Pipeline:
    Load documents
        →
    Filter empty documents
        →
    Chunk documents
        →
    Generate embeddings
        →
    Store vectors
    """

    def __init__(
        self,
        loader: DocumentLoader,
        chunker: TextChunker,
        embedding_model: EmbeddingModel,
        vector_store: InMemoryVectorStore,
    ):
        self.loader = loader
        self.chunker = chunker
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def index_directory(
        self,
        directory_path: str,
    ) -> int:

        # 1. Load documents
        documents = self.loader.load_directory(directory_path)

        print(f"Documents loaded: {len(documents)}")

        # 2. Remove empty documents
        documents = [document for document in documents if document["content"].strip()]
        print(f"Non-empty documents: {len(documents)}")

        # 3. Chunk documents
        chunks = self.chunker.chunk_documents(documents)
        print(f"Chunks created: {len(chunks)}")

        # 4. Extract chunk text
        texts = [chunk["content"] for chunk in chunks]

        # 5. Generate embeddings
        embeddings = self.embedding_model.embed_texts(texts)
        print(f"Embeddings created: {len(embeddings)}")

        # 6. Store each chunk and its embedding
        for chunk, embedding in zip(
            chunks,
            embeddings,
        ):
            self.vector_store.add(
                document=chunk,
                embedding=embedding,
            )

        print(f"Vectors stored: {len(self.vector_store.documents)}")

        # 7. Return number of chunks indexed
        return len(chunks)
