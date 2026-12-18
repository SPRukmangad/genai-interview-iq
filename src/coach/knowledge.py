import hashlib
import json
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from config.settings import settings
from rag.chunker import TextChunker
from rag.embeddings import EmbeddingModel
from rag.reranker import Reranker
from rag.vector_store import InMemoryVectorStore

SUPPORTED = {".html", ".htm", ".md", ".txt", ".pdf"}

# Folders that hold code, static sites or mac metadata rather than notes
SKIP_PARTS = {"__MACOSX", "node_modules", ".venv", "static", "weekend-sessions",
              "weekend-sessions-main", "voice-interviewer", "component_evals", "raw"}


def read_text(path: Path) -> str:
    """
    Extract plain text from one note file.
    """

    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)

    raw = path.read_text(encoding="utf-8", errors="ignore")

    if suffix in (".html", ".htm"):
        soup = BeautifulSoup(raw, "html.parser")

        for tag in soup(["script", "style", "nav", "footer", "svg"]):
            tag.decompose()

        return soup.get_text("\n", strip=True)

    return raw


def nice_source_name(path: Path, root: Path) -> str:
    """
    'D:/.../Week3/memory_mcp_lesson/mcp_explained.html'
    -> 'Week3 / memory_mcp_lesson / mcp_explained'
    """

    relative = path.relative_to(root.parent)

    parts = list(relative.parts[:-1]) + [path.stem]

    return " / ".join(parts)


class KnowledgeBase:
    """
    A persistent RAG index over your own study notes.

    Built once (a few minutes on CPU), then loaded from disk.
    Rebuilt automatically when files are added or changed.
    """

    def __init__(self):
        self.embedding_model = EmbeddingModel(settings.embedding_model)
        self.reranker = Reranker(settings.reranker_model)
        self.cache_dir = Path(settings.knowledge_cache_dir)
        self.store = InMemoryVectorStore()
        self.sources: list[str] = []
        self._cache: dict[tuple, list[dict]] = {}

    # -----------------------------------
    # Indexing
    # -----------------------------------

    def discover_files(self) -> list[tuple[Path, Path]]:

        files = []

        for directory in settings.knowledge_dirs:
            root = Path(directory)

            if not root.exists():
                print(f"[knowledge] folder not found, skipping: {root}")
                continue

            for path in sorted(root.rglob("*")):
                if (
                    path.is_file()
                    and path.suffix.lower() in SUPPORTED
                    and not SKIP_PARTS.intersection(path.parts)
                ):
                    files.append((path, root))

        return files

    def fingerprint(self, files: list[tuple[Path, Path]]) -> str:

        digest = hashlib.sha256()

        for path, _ in files:
            stat = path.stat()
            digest.update(f"{path}|{stat.st_size}|{stat.st_mtime_ns}".encode())

        digest.update(f"{settings.knowledge_chunk_size}|{settings.knowledge_chunk_overlap}".encode())

        return digest.hexdigest()

    def load_or_build(self) -> "KnowledgeBase":

        files = self.discover_files()
        fingerprint = self.fingerprint(files)
        meta_path = self.cache_dir / "meta.json"

        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

            if meta.get("fingerprint") == fingerprint:
                self.store = InMemoryVectorStore.load(str(self.cache_dir))
                self.sources = meta["sources"]
                print(f"[knowledge] loaded {len(self.store.documents)} chunks from cache")
                return self

        self.build(files, fingerprint)

        return self

    def build(self, files: list[tuple[Path, Path]], fingerprint: str):

        chunker = TextChunker(
            chunk_size=settings.knowledge_chunk_size,
            chunk_overlap=settings.knowledge_chunk_overlap,
        )

        seen_content = set()
        chunks = []

        for path, root in files:
            text = read_text(path)

            # The same lesson is often saved twice under different names
            content_hash = hashlib.md5(text.encode()).hexdigest()

            if len(text) < 300 or content_hash in seen_content:
                continue

            seen_content.add(content_hash)

            source = nice_source_name(path, root)
            self.sources.append(source)

            chunks.extend(
                chunker.chunk_documents(
                    [{"source": source, "document_type": path.suffix.lstrip("."), "content": text}]
                )
            )

        # Reuse embeddings of chunks that were already indexed: only new or
        # changed text needs the (slow, CPU) embedding model.
        previous: dict[str, object] = {}

        if (self.cache_dir / "documents.json").exists():
            old = InMemoryVectorStore.load(str(self.cache_dir))
            previous = {
                f"{doc['source']}|{doc['content']}": emb
                for doc, emb in zip(old.documents, old.embeddings)
            }

        keys = [f"{chunk['source']}|{chunk['content']}" for chunk in chunks]
        missing = [i for i, key in enumerate(keys) if key not in previous]

        print(f"[knowledge] {len(chunks)} chunks from {len(self.sources)} files; "
              f"embedding {len(missing)} new chunks...")

        new_embeddings = self.embedding_model.embed_texts([chunks[i]["content"] for i in missing]) if missing else []
        fresh = dict(zip(missing, new_embeddings))

        embeddings = [fresh[i] if i in fresh else previous[keys[i]] for i in range(len(chunks))]

        self.store = InMemoryVectorStore()

        for chunk, embedding in zip(chunks, embeddings):
            self.store.add(document=chunk, embedding=embedding)

        self.store.save(str(self.cache_dir))

        (self.cache_dir / "meta.json").write_text(
            json.dumps({"fingerprint": fingerprint, "sources": self.sources}),
            encoding="utf-8",
        )

        print("[knowledge] index saved")

    # -----------------------------------
    # Search
    # -----------------------------------

    def search(self, query: str, top_k: int = 4, candidates: int = 8) -> list[dict]:
        """
        Two-stage retrieval: vector search for candidates,
        cross-encoder reranking for the final top_k.

        Results are cached: the same topic is asked about several
        turns in a row, and the cross-encoder is the slow part on CPU.
        """

        if not self.store.documents:
            return []

        key = (query, top_k, candidates)

        if key not in self._cache:
            results = self.store.search(self.embedding_model.embed_text(query), top_k=candidates)
            self._cache[key] = self.reranker.rerank(query=query, results=results, top_k=top_k)

        return self._cache[key]

    @staticmethod
    def format_notes(results: list[dict], max_chars: int = 3500) -> str:

        parts = []
        used = 0

        for result in results:
            document = result["document"]
            piece = f"[{document['source']}]\n{document['content']}"

            if used + len(piece) > max_chars:
                break

            parts.append(piece)
            used += len(piece)

        return "\n\n".join(parts)
