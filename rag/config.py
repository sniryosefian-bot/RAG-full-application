"""
All settings in one place, read from environment variables (or a .env file
next to app.py). Swapping a model or moving the LLM to another endpoint is a
settings change, not a code change.
"""

import os
from dataclasses import dataclass, field, replace

from dotenv import load_dotenv

load_dotenv()


def _env(name, default):
    return os.getenv(name, default)


def _env_int(name, default):
    return int(os.getenv(name, default))


def _env_bool(name, default):
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


# English instructions work best even for Hebrew text: the embedding and
# reranker models were trained mostly with English instructions.
DEFAULT_RETRIEVAL_INSTRUCTION = (
    "Given a question about an IT or technical problem, possibly in Hebrew, "
    "retrieve knowledge-base passages that help diagnose or solve it"
)


@dataclass(frozen=True)
class Settings:
    # --- LLM: any OpenAI-compatible endpoint (Ollama, vLLM, Azure OpenAI, an org gateway...) ---
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", "http://localhost:11434/v1"))
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY", "ollama"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "gemma3:4b"))
    llm_temperature: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", "0.1")))

    # --- Images in documents ---
    # Describe images (screenshots, error dialogs) with a vision-capable model at
    # indexing time, so their text and content become searchable.
    image_descriptions: bool = field(default_factory=lambda: _env_bool("IMAGE_DESCRIPTIONS", True))
    # Images are read with Tesseract OCR when it is installed (exact text) and
    # described by a vision model on the same endpoint (content).
    # Turn the vision part off for an endpoint whose model can't see images.
    vision_enabled: bool = field(default_factory=lambda: _env_bool("VISION_ENABLED", True))
    # Empty = LLM_MODEL (gemma3 can read images).
    vision_model: str = field(default_factory=lambda: _env("VISION_MODEL", ""))

    # --- Confluence (optional) ---
    # Cloud: https://<site>.atlassian.net/wiki with your e-mail as CONFLUENCE_USERNAME
    #        and an API token. Server / Data Center: the base URL and a personal
    #        access token, CONFLUENCE_USERNAME empty.
    confluence_url: str = field(default_factory=lambda: _env("CONFLUENCE_URL", "").rstrip("/"))
    confluence_username: str = field(default_factory=lambda: _env("CONFLUENCE_USERNAME", ""))
    confluence_token: str = field(default_factory=lambda: _env("CONFLUENCE_TOKEN", ""))
    # What to sync: space keys and/or page URLs (a page with all its sub-pages), comma separated.
    confluence_sources: str = field(default_factory=lambda: _env("CONFLUENCE_SOURCES", ""))
    # "true", "false", or the path of the organization's CA certificate bundle.
    confluence_verify_ssl: str = field(default_factory=lambda: _env("CONFLUENCE_VERIFY_SSL", "true"))

    # --- Embeddings (local, sentence-transformers) ---
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "microsoft/harrier-oss-v1-0.6b"))
    # Prefix put before every query; models without instructions (e.g. MiniLM) take "".
    query_instruction: str = field(
        default_factory=lambda: _env(
            "QUERY_INSTRUCTION", f"Instruct: {DEFAULT_RETRIEVAL_INSTRUCTION}\nQuery: "
        )
    )

    # --- Reranker (local, Qwen3-Reranker family) ---
    # Off by default: Qwen3-Reranker-0.6B measured worse than no reranker on
    # Hebrew paraphrases (see eval/results.md). Turn on with a larger model
    # (4B / 8B) on a GPU after checking it with the evaluation.
    reranker_model: str = field(default_factory=lambda: _env("RERANKER_MODEL", "Qwen/Qwen3-Reranker-0.6B"))
    rerank_enabled: bool = field(default_factory=lambda: _env_bool("RERANK_ENABLED", False))
    # Passages the reranker scores below this (0..1) are dropped; 0 keeps the top_k.
    rerank_min_score: float = field(default_factory=lambda: float(_env("RERANK_MIN_SCORE", "0")))
    rerank_instruction: str = field(
        default_factory=lambda: _env("RERANK_INSTRUCTION", DEFAULT_RETRIEVAL_INSTRUCTION)
    )

    # Device for local models: auto picks cuda, else cpu. Apple's mps is opt-in
    # (DEVICE=mps): on an 8 GB Mac running Ollama next to it, it intermittently
    # returned wrong embeddings (no error), which silently broke search.
    device: str = field(default_factory=lambda: _env("DEVICE", "auto"))

    # --- Knowledge base storage ---
    kb_dir: str = field(default_factory=lambda: _env("KB_DIR", "./knowledge_base"))

    # --- Chunking ---
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 1200))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 150))
    # Ask the LLM for a one-sentence context per chunk at ingestion (slower ingestion, better retrieval).
    contextual_chunks: bool = field(default_factory=lambda: _env_bool("CONTEXTUAL_CHUNKS", False))

    # --- Retrieval ---
    # Defaults follow eval/results.md: on the sample set the multilingual
    # embedding model alone ranked best; keyword search and the translated
    # query did not add hits. Re-check both on the real knowledge base: keyword
    # search usually pays off with many similar pages and exact error codes.
    #
    # Also search with the question translated to the other language (Hebrew <-> English).
    # Costs one short LLM call per question.
    bilingual_search: bool = field(default_factory=lambda: _env_bool("BILINGUAL_SEARCH", False))
    # Merge vector search with BM25 keyword search.
    hybrid_search: bool = field(default_factory=lambda: _env_bool("HYBRID_SEARCH", False))
    # Weight of keyword (BM25) results relative to vector results when merging.
    bm25_weight: float = field(default_factory=lambda: float(_env("BM25_WEIGHT", "0.3")))
    candidates_k: int = field(default_factory=lambda: _env_int("CANDIDATES_K", 20))
    # Chunks that follow each retrieved chunk in its document, added to the passage
    # (so a matching "symptom" section brings along the "solution" section after it).
    # Off by default: with gemma3:4b the longer passages led to more "not found"
    # answers (eval/results.md). Try 1 with a stronger LLM and measure.
    neighbor_chunks: int = field(default_factory=lambda: _env_int("NEIGHBOR_CHUNKS", 0))
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 5))

    # --- Conversation ---
    history_turns: int = field(default_factory=lambda: _env_int("HISTORY_TURNS", 4))

    def with_overrides(self, **changes):
        return replace(self, **changes)


def resolve_device(device):
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
