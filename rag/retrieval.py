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
            )
            for chunk_id, document, meta in self.kb.get_chunks(candidate_ids)
        ]

        if self.reranker is None:
            return passages[: self.settings.top_k]

        scores = self.reranker.score(query, [p.search_text for p in passages])
        for passage, score in zip(passages, scores):
            passage.score = score
        passages.sort(key=lambda p: p.score, reverse=True)
        relevant = [p for p in passages if p.score >= self.settings.rerank_min_score]
        return (relevant or passages[:FALLBACK_PASSAGES])[: self.settings.top_k]
