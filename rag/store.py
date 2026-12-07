"""
The persistent knowledge base.

Layout of settings.kb_dir:
    files/          the original uploaded files (kept so everything can be
                    re-indexed when the embedding model changes)
    registry.json   the list of documents
    chroma/         vector index; one collection per embedding model

Documents are added once and stay until deleted. Uploading the same file
again is detected (by content hash) and skipped.
"""

import hashlib
import json
import re
import shutil
import threading
import time
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi

from rag.chunking import chunk_markdown
from rag.loaders import SUPPORTED_EXTENSIONS, UnsupportedFileError, load_file
from rag.text import tokenize

EMBED_BATCH = 16


def collection_name(model_name):
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", model_name).strip("-").lower()
    return f"kb-{slug}"[:60].rstrip("-")


class KnowledgeBase:
    def __init__(self, settings, embedder):
        self.settings = settings
        self.embedder = embedder
        self.root = Path(settings.kb_dir)
        self.files_dir = self.root / "files"
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.root / "registry.json"
        self.client = chromadb.PersistentClient(path=str(self.root / "chroma"))
        self.collection = self.client.get_or_create_collection(
            collection_name(embedder.model_name),
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )
        self._lock = threading.Lock()
        self._chunk_cache = None  # (ids, documents, metadatas, bm25)

    # ------------------------------------------------------------ registry

    def _read_registry(self):
        if self.registry_path.exists():
            return json.loads(self.registry_path.read_text(encoding="utf-8"))
        return {}

    def _write_registry(self, registry):
        tmp = self.registry_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.registry_path)

    def documents(self):
        """All documents, newest first."""
        registry = self._read_registry()
        return sorted(
            ({"doc_id": k, **v} for k, v in registry.items()), key=lambda d: d["added_at"], reverse=True
        )

    def chunk_count(self):
        return self.collection.count()

    # ------------------------------------------------------------ add / delete

    def add_file(self, source_path, filename, llm=None, progress=None):
        """
        Index a file. Returns (doc_id, was_new). The file is copied into the
        knowledge base, so the source can be temporary.
        """
        source_path = Path(source_path)
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFileError(f"Unsupported file type: {ext}")

        digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
        doc_id = digest[:16]
        with self._lock:
            if doc_id in self._read_registry():
                return doc_id, False

            stored = self.files_dir / f"{doc_id}{ext}"
            shutil.copyfile(source_path, stored)
            try:
                title, n_chunks = self._index(doc_id, stored, filename, llm, progress)
            except Exception:
                stored.unlink(missing_ok=True)
                self.collection.delete(where={"doc_id": doc_id})
                raise

            registry = self._read_registry()
            registry[doc_id] = {
                "title": title,
                "filename": filename,
                "stored_as": stored.name,
                "sha256": digest,
                "chunks": n_chunks,
                "added_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            self._write_registry(registry)
            self._chunk_cache = None
            return doc_id, True

    def delete(self, doc_id):
        with self._lock:
            registry = self._read_registry()
            entry = registry.pop(doc_id, None)
            self.collection.delete(where={"doc_id": doc_id})
            if entry:
                (self.files_dir / entry["stored_as"]).unlink(missing_ok=True)
            self._write_registry(registry)
            self._chunk_cache = None

    def _index(self, doc_id, path, filename, llm, progress):
        report = progress or (lambda message, fraction: None)
        report("Reading the file…", 0.0)
        loaded = load_file(path)
        chunks = chunk_markdown(
            loaded.markdown, loaded.title, self.settings.chunk_size, self.settings.chunk_overlap
        )
        if not chunks:
            raise ValueError("The file contains no indexable text.")

        if llm is not None and self.settings.contextual_chunks:
            from rag.llm import contextualize_chunk

            for i, chunk in enumerate(chunks):
                report(f"Adding context to chunk {i + 1}/{len(chunks)}…", 0.1 + 0.5 * i / len(chunks))
                chunk.context = contextualize_chunk(llm, loaded.markdown, chunk.text)

        for start in range(0, len(chunks), EMBED_BATCH):
            batch = chunks[start : start + EMBED_BATCH]
            report(f"Embedding chunks {start + 1}-{start + len(batch)} of {len(chunks)}…",
                   0.6 + 0.4 * start / len(chunks))
            texts = [c.embedding_text(loaded.title) for c in batch]
            self.collection.add(
                ids=[f"{doc_id}:{c.index}" for c in batch],
                embeddings=self.embedder.embed_documents(texts),
                documents=texts,
                metadatas=[
                    {
                        "doc_id": doc_id,
                        "title": loaded.title,
                        "filename": filename,
                        "section": c.section,
                        "page": c.page if c.page is not None else -1,
                        "text": c.text,
                        "chunk_index": c.index,
                    }
                    for c in batch
                ],
            )
        report("Done", 1.0)
        return loaded.title, len(chunks)

    # ------------------------------------------------------------ re-indexing

    def missing_documents(self):
        """Documents in the registry that this embedding model's index doesn't have yet."""
        # Chunk ids are "<doc_id>:<n>", so ids alone are enough (no text is loaded).
        indexed = {chunk_id.split(":", 1)[0] for chunk_id in self.collection.get(include=[])["ids"]}
        return [d for d in self.documents() if d["doc_id"] not in indexed]

    def reindex_missing(self, llm=None, progress=None):
        """Index every stored file that the current embedding model hasn't indexed (e.g. after a model change)."""
        missing = self.missing_documents()
        with self._lock:
            for n, doc in enumerate(missing, start=1):
                if progress:
                    progress(f"Re-indexing {doc['filename']} ({n}/{len(missing)})…", (n - 1) / len(missing))
                self._index(doc["doc_id"], self.files_dir / doc["stored_as"], doc["filename"], llm, None)
            self._chunk_cache = None
        return len(missing)

    # ------------------------------------------------------------ search support

    def _chunks(self):
        # Rebuild when another process (e.g. ingest.py) changed the index.
        if self._chunk_cache is not None and len(self._chunk_cache[0]) != self.collection.count():
            self._chunk_cache = None
        if self._chunk_cache is None:
            data = self.collection.get(include=["documents", "metadatas"])
            corpus = [tokenize(d) for d in data["documents"]]
            bm25 = BM25Okapi(corpus) if corpus else None
            self._chunk_cache = (data["ids"], data["documents"], data["metadatas"], bm25)
        return self._chunk_cache

    def keyword_search(self, query, k):
        ids, _, _, bm25 = self._chunks()
        tokens = tokenize(query)
        if bm25 is None or not tokens:
            return []
        scores = bm25.get_scores(tokens)
        ranked = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)
        return [ids[i] for i in ranked[:k] if scores[i] > 0]

    def vector_search(self, query_embedding, k):
        result = self.collection.query(query_embeddings=[query_embedding], n_results=k, include=[])
        return result["ids"][0]

    def get_chunks(self, ids):
        data = self.collection.get(ids=ids, include=["documents", "metadatas"])
        by_id = {i: (d, m) for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])}
        return [(i, *by_id[i]) for i in ids if i in by_id]
