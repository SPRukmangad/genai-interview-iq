from pathlib import Path

from rag.loaders.html_loader import HTMLLoader
from rag.loaders.markdown_loader import MarkdownLoader
from rag.loaders.pdf_loader import PDFLoader


class DocumentLoader:
    def __init__(self):

        self.loaders = {
            ".md": MarkdownLoader(),
            ".pdf": PDFLoader(),
            ".html": HTMLLoader(),
            ".htm": HTMLLoader(),
            ".txt": MarkdownLoader(),
        }

    def load_document(
        self,
        file_path: str,
    ) -> dict:

        path = Path(file_path)

        extension = path.suffix.lower()

        loader = self.loaders.get(extension)

        if loader is None:
            raise ValueError(f"Unsupported file type: {extension}")

        return loader.load(file_path)

    def load_directory(
        self,
        directory_path: str,
    ) -> list[dict]:

        directory = Path(directory_path)

        documents = []

        for file_path in directory.iterdir():
            if not file_path.is_file():
                continue

            try:
                document = self.load_document(str(file_path))

                documents.append(document)

            except ValueError:
                print(f"Skipping unsupported file: {file_path.name}")

        return documents
