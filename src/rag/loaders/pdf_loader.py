from pathlib import Path

from pypdf import PdfReader

from rag.loaders.base import BaseDocumentLoader


class PDFLoader(BaseDocumentLoader):
    def load(self, file_path: str) -> dict:

        path = Path(file_path)

        reader = PdfReader(path)

        pages = []

        for page in reader.pages:
            text = page.extract_text()

            if text:
                pages.append(text)

        content = "\n".join(pages)

        return {
            "source": path.name,
            "document_type": "pdf",
            "content": content,
        }
