from abc import ABC, abstractmethod


class BaseDocumentLoader(ABC):
    @abstractmethod
    def load(self, file_path: str) -> dict:
        """
        Load a document and return normalized content.
        """
        pass
