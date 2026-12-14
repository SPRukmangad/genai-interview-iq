from pathlib import Path

from rag.loaders.base import BaseDocumentLoader


class MarkdownLoader(BaseDocumentLoader):
    def load(self, file_path: str) -> dict:

        path = Path(file_path)

        content = path.read_text(encoding="utf-8")

        return {
            "source": path.name,
            "document_type": "markdown",
            "content": content,
        }
