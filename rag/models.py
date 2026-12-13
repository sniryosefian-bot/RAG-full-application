"""
Local models: the embedding model and the reranker.

Both load once per process (lru_cache) and run in half precision on a GPU
(cuda or Apple mps), which halves their memory use with no practical loss
in quality.
"""

from functools import lru_cache

import numpy as np
import torch
from langchain_core.embeddings import Embeddings

from rag.config import resolve_device

# Upper bound on tokens per chunk fed to the models; chunks are ~1200
# characters, so this only cuts pathological inputs and bounds memory.
MAX_TOKENS = 1024


def _dtype(device):
    return torch.float16 if device in ("cuda", "mps") else torch.float32


@lru_cache(maxsize=4)
def _load_sentence_transformer(model_name, device):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device, model_kwargs={"dtype": _dtype(device)})
    model.max_seq_length = min(model.max_seq_length or MAX_TOKENS, MAX_TOKENS)
    return model


class Embedder(Embeddings):
    """LangChain-compatible wrapper that adds the query instruction to queries only."""

    def __init__(self, model_name, query_instruction="", device="auto"):
        self.model_name = model_name
        self.query_instruction = query_instruction
        self.model = _load_sentence_transformer(model_name, resolve_device(device))

    def embed_documents(self, texts):
        vectors = self.model.encode(texts, batch_size=8, normalize_embeddings=True, convert_to_numpy=True)
        # Half precision on a GPU (seen on Apple mps) now and then overflows to
        # NaN for one text in a batch; encoding that text on its own fixes it.
        for i in np.flatnonzero(~np.isfinite(vectors).all(axis=1)):
            vectors[i] = self.model.encode([texts[i]], normalize_embeddings=True, convert_to_numpy=True)[0]
            if not np.isfinite(vectors[i]).all():
                raise ValueError(f"The embedding model returned invalid values for: {texts[i][:80]!r}")
        return vectors.tolist()

    def embed_query(self, text):
        vector = self.model.encode(
            [self.query_instruction + text], normalize_embeddings=True, convert_to_numpy=True
        )
        return vector[0].tolist()


class Reranker:
    """
    Qwen3-Reranker: an LLM that judges "does this passage answer the query?"
    The score is the probability of it answering "yes" (0..1).
    Implemented as in the official model card so it works for every size
    (0.6B / 4B / 8B) without depending on sentence-transformers support.
    """

    PREFIX = (
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
        'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
        "<|im_end|>\n<|im_start|>user\n"
    )
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, model_name, instruction, device="auto", batch_size=4):
        self.instruction = instruction
        self.batch_size = batch_size
        self.tokenizer, self.model = _load_reranker(model_name, resolve_device(device))
        self.prefix_ids = self.tokenizer.encode(self.PREFIX, add_special_tokens=False)
        self.suffix_ids = self.tokenizer.encode(self.SUFFIX, add_special_tokens=False)
        self.yes_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.no_id = self.tokenizer.convert_tokens_to_ids("no")

    def _format(self, query, doc):
        return f"<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {doc}"

    @torch.no_grad()
    def score(self, query, documents):
        scores = []
        for start in range(0, len(documents), self.batch_size):
            batch = [self._format(query, d) for d in documents[start : start + self.batch_size]]
            encoded = self.tokenizer(
                batch,
                padding=False,
                truncation="longest_first",
                return_attention_mask=False,
                max_length=MAX_TOKENS - len(self.prefix_ids) - len(self.suffix_ids),
            )
            encoded["input_ids"] = [self.prefix_ids + ids + self.suffix_ids for ids in encoded["input_ids"]]
            inputs = self.tokenizer.pad(encoded, padding=True, return_tensors="pt")
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            logits = self.model(**inputs).logits[:, -1, :]
            pair = torch.stack([logits[:, self.no_id], logits[:, self.yes_id]], dim=1).float()
            scores.extend(torch.nn.functional.softmax(pair, dim=1)[:, 1].tolist())
        return scores


@lru_cache(maxsize=2)
def _load_reranker(model_name, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=_dtype(device)).to(device).eval()
    return tokenizer, model
