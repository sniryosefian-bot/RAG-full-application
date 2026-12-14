"""Wires the parts together: knowledge base, retriever and LLM."""

from dataclasses import dataclass, field

from rag.llm import make_llm, rewrite_question, stream_answer, translate_query
from rag.models import Embedder, Reranker
from rag.retrieval import Retriever
from rag.store import KnowledgeBase


@dataclass
class Answer:
    search_queries: list  # what was actually searched (rewritten follow-up, translation)
    passages: list
    stream: object = field(repr=False)  # generator of answer text pieces


class Assistant:
    def __init__(self, settings):
        self.settings = settings
        self.embedder = Embedder(settings.embedding_model, settings.query_instruction, settings.device)
        self.reranker = (
            Reranker(settings.reranker_model, settings.rerank_instruction, settings.device)
            if settings.rerank_enabled
            else None
        )
        self.kb = KnowledgeBase(settings, self.embedder)
        self.retriever = Retriever(self.kb, self.embedder, self.reranker, settings)
        self.llm = make_llm(settings)
        self.precise_llm = make_llm(settings, temperature=0)

    def ask(self, question, history=()):
        history = list(history)[-2 * self.settings.history_turns :]
        queries = [rewrite_question(self.precise_llm, history, question)]
        # Also search the question as asked: a rewrite can pull in an earlier
        # topic and miss what a new question is about.
        if queries[0] != question:
            queries.append(question)
        if self.settings.bilingual_search:
            queries.append(translate_query(self.precise_llm, queries[0]))
        passages = self.retriever.search(queries)
        return Answer(queries, passages, stream_answer(self.llm, question, passages, history, queries[0]))

    def apply_settings(self, settings):
        """
        Use changed settings (LLM endpoint, Confluence, search options) right away,
        without reloading the local models. Embedding / reranker changes need a restart.
        """
        self.settings = settings
        self.kb.apply_settings(settings)
        self.retriever.settings = settings
        self.llm = make_llm(settings)
        self.precise_llm = make_llm(settings, temperature=0)

    def add_file(self, path, filename, progress=None):
        return self.kb.add_file(path, filename, llm=self.precise_llm, progress=progress)

    def sync_confluence(self, sources, progress=None):
        """Sync Confluence spaces / page trees (see rag/confluence.py). Returns a SyncResult."""
        from rag.confluence import ConfluenceClient, sync

        client = ConfluenceClient.from_settings(self.settings)
        return sync(self.kb, client, sources, llm=self.precise_llm, progress=progress)
