"""
Hybrid retrieval:
  1. vector search (meaning) and BM25 keyword search (exact terms such as
     error codes, product names, commands) each return candidates;
  2. the two rankings are merged with Reciprocal Rank Fusion;
  3. a cross-encoder reranker reads each candidate together with the
     question and keeps the passages that really answer it.
"""

from collections import defaultdict
from dataclasses import dataclass

RRF_K = 60
# If nothing passes the reranker threshold, still hand over this many (low confidence).
FALLBACK_PASSAGES = 2


@dataclass
class Passage:
    chunk_id: str
    text: str
    title: str
    section: str
    page: int | None
    filename: str
    doc_id: str
    score: float
    search_text: str
    url: str = ""  # link to the source page (Confluence)


class Retriever:
    def __init__(self, kb, embedder, reranker, settings):
        self.kb = kb
        self.embedder = embedder
        self.reranker = reranker
        self.settings = settings

    def search(self, queries):
        """
        queries: one query, or several phrasings of it (e.g. the question and
        its translation). The first one is used for reranking.
        """
        queries = [queries] if isinstance(queries, str) else [q for q in queries if q]
        query = queries[0]
        total = self.kb.chunk_count()
        if total == 0:
            return []
        k = min(self.settings.candidates_k, total)

        fused = defaultdict(float)
        for phrasing in queries:
            for rank, chunk_id in enumerate(self.kb.vector_search(self.embedder.embed_query(phrasing), k)):
                fused[chunk_id] += 1 / (RRF_K + rank + 1)
            if self.settings.hybrid_search:
                for rank, chunk_id in enumerate(self.kb.keyword_search(phrasing, k)):
                    fused[chunk_id] += self.settings.bm25_weight / (RRF_K + rank + 1)

        candidate_ids = sorted(fused, key=fused.get, reverse=True)[:k]
        passages = [
            Passage(
                chunk_id=chunk_id,
                text=meta["text"],
                title=meta["title"],
                section=meta["section"],
                page=meta["page"] if meta["page"] >= 0 else None,
                filename=meta["filename"],
                doc_id=meta["doc_id"],
                score=fused[chunk_id],
                search_text=document,
                url=meta.get("url", ""),
            )
            for chunk_id, document, meta in self.kb.get_chunks(candidate_ids)
        ]

        if self.reranker is None:
            return self._with_neighbors(passages[: self.settings.top_k])

        scores = self.reranker.score(query, [p.search_text for p in passages])
        for passage, score in zip(passages, scores):
            passage.score = score
        passages.sort(key=lambda p: p.score, reverse=True)
        relevant = [p for p in passages if p.score >= self.settings.rerank_min_score]
        return self._with_neighbors((relevant or passages[:FALLBACK_PASSAGES])[: self.settings.top_k])

    def _with_neighbors(self, passages):
        """
        Append to each passage the chunks that follow it in its document.
        Pages often put the symptom (which matches the question) and the fix
        (which the answer needs) in separate sections, so separate chunks.
        """
        n = self.settings.neighbor_chunks
        if not n:
            return passages
        selected = {p.chunk_id for p in passages}
        wanted = {}
        for p in passages:
            doc_id, index = p.chunk_id.rsplit(":", 1)
            wanted[p.chunk_id] = [f"{doc_id}:{int(index) + i}" for i in range(1, n + 1)]
        neighbors = {i: meta for i, _, meta in self.kb.get_chunks([i for ids in wanted.values() for i in ids])}
        for p in passages:
            for neighbor_id in wanted[p.chunk_id]:
                if neighbor_id in selected or neighbor_id not in neighbors:
                    break  # stop at a passage that is already shown, or the end of the document
                selected.add(neighbor_id)
                p.text = f"{p.text}\n\n{neighbors[neighbor_id]['text']}"
        return passages
