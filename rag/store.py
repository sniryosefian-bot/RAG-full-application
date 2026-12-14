"""
The persistent knowledge base.

Layout of settings.kb_dir:
    files/          the original uploaded files, and Confluence pages as
                    Markdown (kept so everything can be re-indexed when the
                    embedding model changes)
    images/         images found in documents, shown next to the answers
    image_descriptions.json   cache of what the vision model said about each image
    registry.json   the list of documents
    chroma/         vector index; one collection per embedding model

Documents are added once and stay until deleted. Uploading the same file
again is detected (by content hash) and skipped. Confluence pages are
updated in place when they change (see rag/confluence.py).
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
from rag.images import ImageDescriber, image_ids, insert_descriptions, strip_markers
from rag.llm import question_language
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
        self.images_dir = self.root / "images"
        self.images_dir.mkdir(exist_ok=True)
        self.describer = self._describer(settings)
        self.registry_path = self.root / "registry.json"
        self.client = chromadb.PersistentClient(path=str(self.root / "chroma"))
        self.collection = self.client.get_or_create_collection(
            collection_name(embedder.model_name),
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )
        self._lock = threading.Lock()
        self._chunk_cache = None  # (ids, documents, metadatas, bm25)

    def _describer(self, settings):
        if not settings.image_descriptions:
            return None
        return ImageDescriber(settings, self.root / "image_descriptions.json")

    def apply_settings(self, settings):
        """New LLM / vision settings for the next documents (the index and storage stay)."""
        self.settings = settings
        self.describer = self._describer(settings)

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
                result = self._index(doc_id, stored, filename, llm, progress)
            except Exception:
                stored.unlink(missing_ok=True)
                self.collection.delete(where={"doc_id": doc_id})
                raise

            registry = self._read_registry()
            registry[doc_id] = {
                "filename": filename,
                "stored_as": stored.name,
                "sha256": digest,
                "added_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                **result,
            }
            self._write_registry(registry)
            self._chunk_cache = None
            return doc_id, True

    def upsert_markdown(self, doc_id, markdown, images, entry, llm=None, progress=None):
        """
        Add or replace a document given as Markdown (with image markers and
        the images' bytes), e.g. a Confluence page. `entry` is stored in the
        registry and must include "filename"; its "url" is kept with every chunk.
        """
        with self._lock:
            for image_id, data in images.items():
                path = self.images_dir / image_id
                if not path.exists():
                    path.write_bytes(data)
            stored = self.files_dir / f"{doc_id}.md"
            stored.write_text(markdown, encoding="utf-8")
            self.collection.delete(where={"doc_id": doc_id})
            try:
                result = self._index(doc_id, stored, entry["filename"], llm, progress, url=entry.get("url", ""))
            except Exception:
                self.collection.delete(where={"doc_id": doc_id})
                registry = self._read_registry()
                if doc_id not in registry:
                    stored.unlink(missing_ok=True)
                raise
            registry = self._read_registry()
            registry[doc_id] = {
                "stored_as": stored.name,
                "added_at": registry.get(doc_id, {}).get("added_at", time.strftime("%Y-%m-%d %H:%M:%S")),
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                **entry,
                **result,
            }
            self._write_registry(registry)
            self._remove_unused_images(registry)
            self._chunk_cache = None

    def update_entry(self, doc_id, **fields):
        """Change registry fields of a document without re-indexing it."""
        with self._lock:
            registry = self._read_registry()
            if doc_id in registry:
                registry[doc_id].update(fields)
                self._write_registry(registry)

    def delete(self, doc_id):
        with self._lock:
            registry = self._read_registry()
            entry = registry.pop(doc_id, None)
            self.collection.delete(where={"doc_id": doc_id})
            if entry:
                (self.files_dir / entry["stored_as"]).unlink(missing_ok=True)
            self._write_registry(registry)
            self._remove_unused_images(registry)
            self._chunk_cache = None

    def _remove_unused_images(self, registry):
        used = {i for entry in registry.values() for i in entry.get("images", [])}
        for path in self.images_dir.iterdir():
            if path.name not in used:
                path.unlink(missing_ok=True)

    def image_path(self, image_id):
        path = self.images_dir / image_id
        return path if path.exists() else None

    def _describe_images(self, loaded, report):
        """
        Save the document's images and put their descriptions into its Markdown.
        Returns (markdown, image ids, number of images that couldn't be described).
        """
        ids = image_ids(loaded.markdown)
        for image_id in ids:
            path = self.images_dir / image_id
            if image_id in loaded.images and not path.exists():
                path.write_bytes(loaded.images[image_id])
        if not ids or self.describer is None:
            return loaded.markdown, ids, 0

        language = question_language(strip_markers(loaded.markdown))
        descriptions, failed, last_error = {}, 0, None
        for n, image_id in enumerate(ids, start=1):
            path = self.images_dir / image_id
            if not path.exists():
                continue
            report(f"Describing image {n}/{len(ids)}…", 0.05 + 0.25 * (n - 1) / len(ids))
            before = loaded.markdown.split(f"[[image:{image_id}]]", 1)[0]
            try:
                descriptions[image_id] = self.describer.describe(
                    image_id, path.read_bytes(), loaded.title, strip_markers(before), language
                )
            except Exception as error:  # a model without vision, a timeout...: index the text anyway
                failed += 1
                last_error = error
        if failed:
            report(f"{failed} of {len(ids)} images couldn't be described ({last_error})", 0.3)
        return insert_descriptions(loaded.markdown, descriptions), ids, failed

    def _index(self, doc_id, path, filename, llm, progress, url=""):
        report = progress or (lambda message, fraction: None)
        report("Reading the file…", 0.0)
        loaded = load_file(path)
        markdown, images, failed_images = self._describe_images(loaded, report)
        chunks = chunk_markdown(markdown, loaded.title, self.settings.chunk_size, self.settings.chunk_overlap)
        if not chunks:
            raise ValueError("The file contains no indexable text.")

        if llm is not None and self.settings.contextual_chunks:
            from rag.llm import contextualize_chunk

            for i, chunk in enumerate(chunks):
                report(f"Adding context to chunk {i + 1}/{len(chunks)}…", 0.1 + 0.5 * i / len(chunks))
                chunk.context = contextualize_chunk(llm, strip_markers(markdown), strip_markers(chunk.text))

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
                        "url": url,
                    }
                    for c in batch
                ],
            )
        report("Done", 1.0)
        return {"title": loaded.title, "chunks": len(chunks), "images": images, "images_failed": failed_images}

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
                self._index(doc["doc_id"], self.files_dir / doc["stored_as"], doc["filename"], llm, None,
                            url=doc.get("url", ""))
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
