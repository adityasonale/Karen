"""
The document index: the owner's files, chunked and embedded in one Qdrant
collection (docs/rag-plan.md, step 2).

Sources are folders by name: "vault" (the Obsidian vault) and "documents"
(data/documents, filled from GCS on the VM). The files are the truth and the
collection is derived from them. sync() brings it in line:
  - a new or changed file (content hash differs) is re-chunked; its chunks are
    upserted under stable ids, then chunks it no longer has are deleted
  - a file that's gone has its chunks deleted
  - an unchanged file is skipped, so a restart with no edits embeds nothing
The hashes live in the chunks' payloads, so the index describes itself: a wiped
or half-written collection heals on the next sync.

Each point has a dense vector (the embedder) and a sparse BM25 vector, which
the Qdrant server builds from the text itself (IDF modifier), so keyword search
always matches what's indexed. The collection's metadata records the embedding
model and chunker settings; when they change, the collection is rebuilt.
"""
import hashlib
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from pypdf import PdfReader
from qdrant_client import models

from document_services.chunking import chunk_markdown, chunk_pages
from utils.logger import get_logger

logger = get_logger(__name__)

# Bump when chunking changes in a way that should re-chunk every file.
CHUNKER_VERSION = 1
BM25_MODEL = "qdrant/bm25"
DENSE, SPARSE = "dense", "bm25"
ACCESS_LEVELS = ("owner", "family", "public")
# Who may read which chunks, by the speaker's relationship (core/identity.py).
# A relationship not listed here (or no speaker) sees only public chunks.
_VISIBLE = {"owner": ACCESS_LEVELS, "family": ("family", "public")}
SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}
_ID_NAMESPACE = uuid.UUID("6f1c2a4e-9b7d-4c3a-8e5f-2d1b0a9c8e7f")
_BATCH = 64


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    unchanged: int = 0
    chunks_embedded: int = 0


class DocumentIndex:
    def __init__(self, client, collection: str, embed: Callable[[str], list[float]],
                 count_tokens: Callable[[str], int], embed_model: str, embedding_dim: int,
                 chunk_tokens: int):
        self._client = client
        self._collection = collection
        self._embed = embed
        self._count_tokens = count_tokens
        self._dim = embedding_dim
        self._chunk_tokens = chunk_tokens
        self._metadata = {"embed_model": embed_model, "embedding_dim": embedding_dim,
                          "chunker": CHUNKER_VERSION, "chunk_tokens": chunk_tokens}
        # One sync at a time: startup, every search (search_documents) and every note change sync.
        self._lock = threading.Lock()

    @property
    def collection(self) -> str:
        return self._collection

    def sync(self, roots: dict[str, str]) -> SyncReport:
        """Bring the collection in line with the files under `roots` ({source name: folder})."""
        with self._lock:
            return self._sync(roots)

    def _sync(self, roots: dict[str, str]) -> SyncReport:
        self._ensure_collection()
        report = SyncReport()
        indexed = self._indexed_files()
        present = set()

        for source, root in roots.items():
            for path in _files(Path(root)):
                rel = path.relative_to(root).as_posix()
                key = (source, rel)
                present.add(key)
                try:
                    data = path.read_bytes()
                    digest = hashlib.sha256(data).hexdigest()
                    old = indexed.get(key)
                    if old and old[0] == digest:
                        report.unchanged += 1
                        continue
                    report.chunks_embedded += self._index_file(source, rel, path, data, digest,
                                                               old[1] if old else set())
                    (report.updated if old else report.added).append(f"{source}/{rel}")
                except Exception as e:
                    logger.warning("Couldn't index %s/%s: %s", source, rel, e)
                    report.failed.append(f"{source}/{rel}")

        for key in indexed.keys() - present:
            self._client.delete(self._collection, points_selector=list(indexed[key][1]))
            report.removed.append(f"{key[0]}/{key[1]}")

        changed = report.added or report.updated or report.removed or report.failed
        # Runs before every search: quiet unless something changed.
        (logger.info if changed else logger.debug)("Document index synced: %d added, %d updated, %d removed, %d unchanged, "
                    "%d failed, %d chunks embedded", len(report.added), len(report.updated),
                    len(report.removed), report.unchanged, len(report.failed), report.chunks_embedded)
        return report

    def rebuild(self, roots: dict[str, str]) -> SyncReport:
        """Drop the collection and index everything again."""
        if self._client.collection_exists(self._collection):
            self._client.delete_collection(self._collection)
        return self.sync(roots)

    # ------------------------------------------------------------------

    def _ensure_collection(self) -> None:
        if self._client.collection_exists(self._collection):
            existing = self._client.get_collection(self._collection).config.metadata or {}
            if existing == self._metadata:
                return
            logger.warning("Document index settings changed (%s → %s): rebuilding '%s'",
                           existing, self._metadata, self._collection)
            self._client.delete_collection(self._collection)

        self._client.create_collection(
            self._collection,
            vectors_config={DENSE: models.VectorParams(size=self._dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
            metadata=self._metadata,
        )
        for name in ("source", "path", "category", "access"):
            self._client.create_payload_index(self._collection, name, models.PayloadSchemaType.KEYWORD)
        logger.info("Created document index '%s'", self._collection)

    def _indexed_files(self) -> dict[tuple[str, str], tuple[str, set]]:
        """{(source, path): (content_hash, point ids)} for everything in the collection."""
        files: dict[tuple[str, str], tuple[str, set]] = {}
        offset = None
        while True:
            points, offset = self._client.scroll(
                self._collection, limit=256, offset=offset,
                with_payload=["source", "path", "content_hash"], with_vectors=False)
            for p in points:
                key = (p.payload["source"], p.payload["path"])
                digest, ids = files.get(key, (p.payload["content_hash"], set()))
                ids.add(p.id)
                files[key] = (digest, ids)
            if offset is None:
                return files

    def _index_file(self, source: str, rel: str, path: Path, data: bytes, digest: str,
                    old_ids: set) -> int:
        """Upsert the file's chunks, then delete its chunks that no longer exist. Returns chunks embedded."""
        title = path.stem.replace("-", " ").replace("_", " ")
        meta: dict = {}
        if path.suffix.lower() in (".md", ".markdown"):
            meta, chunks = chunk_markdown(data.decode("utf-8-sig"), title,
                                          self._count_tokens, self._chunk_tokens)
        elif path.suffix.lower() == ".pdf":
            pages = [page.extract_text() or "" for page in PdfReader(path).pages]
            chunks = chunk_pages(pages, title, self._count_tokens, self._chunk_tokens)
        else:
            chunks = chunk_pages([data.decode("utf-8-sig")], title, self._count_tokens, self._chunk_tokens)

        access = meta.get("access", "owner")
        if access not in ACCESS_LEVELS:
            logger.warning("%s/%s: access '%s' isn't one of %s, using 'owner'", source, rel, access, ACCESS_LEVELS)
            access = "owner"
        tags = meta.get("tags") or []
        base = {
            "source": source, "path": rel, "category": rel.split("/")[0] if "/" in rel else "",
            "title": title, "access": access, "type": meta.get("type"),
            "tags": tags if isinstance(tags, list) else [tags], "content_hash": digest,
        }
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(_ID_NAMESPACE, f"{source}:{rel}#{c.heading_path}#{c.ordinal}")),
                vector={DENSE: self._embed(c.text),
                        SPARSE: models.Document(text=c.text, model=BM25_MODEL)},
                payload={**base, "heading_path": c.heading_path, "chunk": c.ordinal, "text": c.text},
            )
            for c in chunks
        ]
        for i in range(0, len(points), _BATCH):
            self._client.upsert(self._collection, points=points[i:i + _BATCH])
        stale = old_ids - {p.id for p in points}
        if stale:
            self._client.delete(self._collection, points_selector=list(stale))
        return len(points)


def visible_access(relationship: str | None) -> tuple[str, ...]:
    """The access levels this speaker may read: owner all, family family + public, anyone else public."""
    return _VISIBLE.get(relationship or "", ("public",))


def document_roots(config: dict) -> dict[str, str]:
    """The folders to index: data/documents always, the vault when one is configured."""
    roots = {"documents": config["document_paths"]["base"]}
    vault = (config.get("vault") or {}).get("path")
    if vault:
        roots["vault"] = vault
    return roots


def index_from_config(config: dict, client, embed: Callable[[str], list[float]]) -> DocumentIndex:
    """The document index as config.yaml (knowledge, minilm) describes it."""
    from transformers import AutoTokenizer
    from settings import MINILM_CONFIG

    tokenizer = AutoTokenizer.from_pretrained(MINILM_CONFIG["model_path"])
    knowledge = config["knowledge"]
    return DocumentIndex(
        client, knowledge["collection"], embed,
        count_tokens=lambda text: len(tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]),
        embed_model=Path(MINILM_CONFIG["model_path"]).name, embedding_dim=MINILM_CONFIG["embedding_dim"],
        chunk_tokens=knowledge["chunk_tokens"],
    )


def _files(root: Path):
    """Indexable files under root, skipping hidden folders (.obsidian, .git, .trash) and files."""
    if not root.is_dir():
        logger.warning("Document folder %s doesn't exist, skipping", root)
        return
    for path in sorted(root.rglob("*")):
        rel_parts = path.relative_to(root).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if path.is_file() and path.suffix.lower() in SUFFIXES:
            yield path
