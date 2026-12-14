from pathlib import Path

from bs4 import BeautifulSoup

from rag.loaders.base import BaseDocumentLoader


class HTMLLoader(BaseDocumentLoader):
    def load(self, file_path: str) -> dict:

        path = Path(file_path)

        html = path.read_text(encoding="utf-8")

        soup = BeautifulSoup(
            html,
            "html.parser",
        )

        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()

        content = soup.get_text(
            separator="\n",
            strip=True,
        )

        return {
            "source": path.name,
            "document_type": "html",
            "content": content,
        }
