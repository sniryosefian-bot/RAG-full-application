# Troubleshooting Assistant (Hebrew / English RAG)

A retrieval-augmented assistant that answers technical-support questions from the organization's knowledge pages. Documents are mostly Hebrew with English mixed in, and every part of the pipeline is built for that.

## What it does

- **Persistent knowledge base.** Upload documents once (PDF, Word, HTML, Markdown, text) and they stay. Re-uploading the same file is detected and skipped, and documents can be removed one by one.
- **Hebrew-correct PDF reading.** PDFs store Hebrew in visual order, so most extractors return reversed words, flipped numbers and broken English inside Hebrew lines. Here, glyph positions are used to rebuild the real reading order. See `rag/bidi.py`.
- **Structure-aware chunks.** Documents are split at headings, so each passage covers one problem. Every passage carries its document title and heading path ("VPN > Error 809") and its page.
- **Multilingual semantic search.** `harrier-oss-v1` embeddings match a Hebrew question to the right passage even when the wording differs completely.
- **Optional search boosters, chosen by measurement.** Each one is a single setting, off by default because it didn't add hits on the sample set (see the results below):
  - **BM25 keyword search** (`HYBRID_SEARCH`), merged with Reciprocal Rank Fusion. It understands Hebrew prefixes, so "במדפסת" matches "מדפסת".
  - **Bilingual query** (`BILINGUAL_SEARCH`): the question is also searched in its translation, Hebrew ↔ English.
  - **Cross-encoder reranker** (`RERANK_ENABLED`, Qwen3-Reranker 0.6B / 4B / 8B).
  - **LLM-written context per passage** (`CONTEXTUAL_CHUNKS`).
- **Conversation memory.** Follow-ups such as "I tried that and it still fails" are rewritten into a standalone search query using the conversation.
- **Grounded, cited answers.** Answers are streamed in the user's language, with numbered steps and `[n]` citations. When the knowledge base has no answer, the assistant says so instead of guessing.
- **Swappable models.** The LLM is any OpenAI-compatible endpoint (Ollama locally, or an organizational gateway). The embedding model and reranker are set in `.env`. Changing a model is a settings change, not a code change.
- **Evaluation harness.** It measures retrieval and answers on a question set, so model and setting choices are made from numbers.

## Architecture

```
upload ──► loaders.py ──► chunking.py ──► store.py ──────────────┐
           PDF/Word/HTML   heading-aware    Chroma (vectors)      │
           → Markdown      passages         + BM25 (keywords)     │
                                            + original files      │
question ─► llm.rewrite_question ─► retrieval.py ─────────────────┘
            (follow-ups)            vector [+ BM25 → RRF] [+ reranker] → top passages
                                                    │
                                    llm.stream_answer (cited, user's language) ─► app.py
```

| File | Role |
|---|---|
| `app.py` | Streamlit UI |
| `ingest.py` | Bulk-load a folder; re-index after a model change |
| `rag/config.py` | All settings (from `.env`) |
| `rag/bidi.py` | Hebrew/English reading-order repair for PDFs |
| `rag/loaders.py` | PDF, Word, HTML, Markdown → Markdown with headings |
| `rag/chunking.py` | Heading-aware passages |
| `rag/text.py` | Hebrew-aware tokenization for keyword search |
| `rag/models.py` | Embedding model and reranker |
| `rag/store.py` | Persistent knowledge base |
| `rag/retrieval.py` | Hybrid search and reranking |
| `rag/llm.py`, `rag/prompts.py` | LLM client and prompts |
| `rag/pipeline.py` | Wires it together |
| `eval/` | Sample knowledge base, questions, evaluation script |
| `tests/` | Fast tests for Hebrew reading order, tokenization, loading, chunking (`python -m unittest discover tests`) |

## Setup

1. Python 3.11 and [Ollama](https://ollama.com) (or access to an OpenAI-compatible LLM endpoint).
2. Install:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ollama pull gemma3:4b
   ```
3. Optional: `cp .env.example .env` and edit. The defaults work with local Ollama.
4. Run:
   ```bash
   streamlit run app.py
   ```
   The first start downloads the embedding model and the reranker from Hugging Face (about 1.2 GB each).

To load a whole folder of documents:
```bash
python ingest.py path/to/folder
```

## Choosing models for your hardware

| | Laptop (8–16 GB) | GPU server (24–48 GB) | Large GPU (80 GB+) |
|---|---|---|---|
| `EMBEDDING_MODEL` | `microsoft/harrier-oss-v1-0.6b` | `Qwen/Qwen3-Embedding-8B` | `microsoft/harrier-oss-v1-27b` |
| `RERANKER_MODEL` | `Qwen/Qwen3-Reranker-0.6B` | `Qwen/Qwen3-Reranker-4B` | `Qwen/Qwen3-Reranker-8B` |
| `LLM_MODEL` (local) | `gemma3:4b` | Gemma 4 12B/26B | Gemma 4 31B, or the organization's endpoint |

After changing `EMBEDDING_MODEL`, re-index (sidebar button or `python ingest.py --reindex`). The original files are kept in `knowledge_base/files/`, so nothing has to be uploaded again. Pick between candidate models by running the evaluation on your own documents.

## Moving to an organizational LLM endpoint

Set these in `.env`, then restart:
```
LLM_BASE_URL=https://<endpoint>/v1
LLM_API_KEY=<key>
LLM_MODEL=<model name>
```
Any server that speaks the OpenAI chat API works: vLLM, LiteLLM, Azure OpenAI, TGI and others.

## Evaluation

```bash
python -m eval.run_eval baseline                 # the original app's pipeline
python -m eval.run_eval retrieval [--rerank]     # vector / + bilingual / + BM25 (/ + reranker)
python -m eval.run_eval retrieval --embedding Qwen/Qwen3-Embedding-0.6B
python -m eval.run_eval answers                  # end-to-end answers
python -m eval.run_eval answers --baseline       # the original app's answers (llama3)
python -m eval.run_eval rescore                  # re-check saved answers after changing the checks
python -m eval.run_eval report                   # writes eval/results.md
```

`eval/questions.jsonl` covers direct questions, paraphrases with no shared words, bare error codes, cross-language questions (English question, Hebrew page and the reverse), follow-ups that depend on the conversation, and questions the knowledge base can't answer. To evaluate on your own pages, use `--kb-files <folder> --questions <file>` with the same JSON format.

### Results on the sample set

These were measured on an M1 with 8 GB RAM, over 8 documents (28 passages) and 37 questions. Full tables are in `eval/results.md`.

**Retrieval** (34 answerable questions; Hit@k means the right passage is among the first k results):

| Configuration | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| Original app (MiniLM, 1000-char chunks, top 3) | 0.18 | 0.26 | 0.21 |
| **harrier-oss-v1-0.6b, vector search (default)** | **0.85** | **0.94** | **0.90** |
| harrier + contextual chunks | 0.85 | 0.97 | 0.91 |
| Qwen3-Embedding-0.6B, vector search | 0.76 | 0.94 | 0.85 |
| harrier + BM25 (weight 0.3) + bilingual query | 0.74 | 0.94 | 0.83 |

**Answers** (gemma3:4b, all 37 questions):

| | Score |
|---|---|
| All required facts present (answerable questions) | 0.79 |
| Says "not found" when the knowledge base has no answer | 1.00 |
| Cites sources | 0.91 |
| Answers in the question's language | 0.92 |
| Time per answer on the M1 | ~20 s |

**What the numbers say**

- **Where the big gain came from.** Three changes account for it: a multilingual embedding model, correct Hebrew PDF reading, and passages cut at headings. Together they took Hit@3 from 0.26 to 0.94.
- **What didn't help on this set.**
  - Keyword search lowered Hit@1 at every weight tried.
  - The translated (bilingual) query didn't help either. The 4B model translated "טימס" as "Times".
  - `Qwen3-Reranker-0.6B` ranked relevant Hebrew passages *below* irrelevant ones, and took 28 s per question on this machine.

  All three are off by default and kept as settings. Re-check them on the real knowledge base, where many similar pages and exact error codes make keyword search more useful, and with larger rerankers on a GPU.
- **Where the remaining errors come from.** Most come from the small local LLM: copying a Hebrew passage into an English answer, or dropping a step. Moving to a stronger endpoint should fix most of them; re-run `python -m eval.run_eval answers` to confirm.
- **Caveat.** This is a small set built from synthetic pages, so one question is about 3 points. Before choosing final models, build a question set from real support tickets.

## Notes

- **Scanned PDFs** have no text layer and need OCR first. They are reported as "No text found".
- **PDF license.** PDF reading uses PyMuPDF, which is AGPL-3.0. If that is a problem for your organization, `rag/loaders.py::_load_pdf` is the only place to change. The reading-order repair in `rag/bidi.py` works with any extractor that gives glyph positions.
- **Data location.** Everything is stored under `knowledge_base/` (see `KB_DIR`): original files, the registry and the vector index. Back up that folder to keep the knowledge base.

## License

This project is for educational purposes.
