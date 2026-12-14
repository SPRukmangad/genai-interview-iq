from langchain_text_splitters import RecursiveCharacterTextSplitter


class TextChunker:
    """
    Splits documents using LangChain's
    RecursiveCharacterTextSplitter.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )

    def chunk_text(
        self,
        text: str,
    ) -> list[str]:

        if not text.strip():
            return []

        return self.text_splitter.split_text(text)

    def chunk_documents(
        self,
        documents: list[dict],
    ) -> list[dict]:

        chunks = []

        for document in documents:
            text_chunks = self.chunk_text(document["content"])

            for index, chunk in enumerate(text_chunks):
                chunks.append(
                    {
                        "chunk_id": (f"{document['source']}_{index}"),
                        "source": document["source"],
                        "document_type": document.get("document_type"),
                        "content": chunk,
                    }
                )

        return chunks
