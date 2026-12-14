# ALM Chat (Hebrew / English RAG)

ALM Chat is a retrieval-augmented assistant that answers technical-support questions from the organization's knowledge pages. Documents are mostly Hebrew with English mixed in, and every part of the pipeline is built for that.

## What it does

- **Chat for everyone, admin page for the knowledge base.** Users only ask questions. An administrator (password, `ADMIN_PASSWORD`) adds and removes documents, connects and syncs Confluence, and changes the LLM endpoint and search options, all from the app. See [The admin page](#the-admin-page).
- **Persistent knowledge base.** Upload documents once (PDF, Word, HTML, Markdown, text, images) and they stay. Re-uploading the same file is detected and skipped, and documents can be removed one by one.
- **Confluence sync.** Sync whole spaces, or a page with all its sub-pages, from Confluence Cloud or Server / Data Center. New pages are added, edited pages are re-indexed, and deleted pages are removed. Answers link back to the page. Sync from the admin page, or on a schedule with `python ingest.py --confluence`.
- **Images are part of the knowledge.** Screenshots in Confluence pages, Word files and PDFs (and uploaded image files) are read at indexing time:
  - Tesseract OCR reads the exact text, such as error codes and dialog messages. It is optional and used when installed.
  - A vision model describes what the image shows.
  - A question about an error that appears only in a screenshot finds that page, and the screenshot is shown with the sources.
- **Hebrew-correct PDF reading.** PDFs store Hebrew in visual order, so most extractors return reversed words, flipped numbers and broken English inside Hebrew lines. Here, glyph positions are used to rebuild the real reading order. See `rag/bidi.py`.
- **Structure-aware chunks.** Documents are split at headings, so each passage covers one problem. Every passage carries its document title and heading path ("VPN > Error 809") and its page. Optionally, a retrieved passage brings along the section that follows it (`NEIGHBOR_CHUNKS`), so a matching "symptom" section arrives with its "solution". This is off by default because it lowered answer quality with the 4B model; try it with a stronger LLM.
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
upload ──────► loaders.py ──► images.py ──► chunking.py ──► store.py ─┐
confluence.py  PDF/Word/HTML   OCR + vision   heading-aware   Chroma     │
(sync)         → Markdown      descriptions   passages        + BM25     │
                                                              + files    │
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
| `rag/loaders.py` | PDF, Word, HTML, Markdown, images → Markdown with headings and image markers |
| `rag/images.py` | Image filtering, OCR, vision descriptions (cached) |
| `rag/confluence.py` | Confluence client and sync (Cloud and Server / Data Center) |
| `rag/chunking.py` | Heading-aware passages |
| `rag/text.py` | Hebrew-aware tokenization for keyword search |
| `rag/models.py` | Embedding model and reranker |
| `rag/store.py` | Persistent knowledge base |
| `rag/retrieval.py` | Hybrid search and reranking |
| `rag/llm.py`, `rag/prompts.py` | LLM client and prompts |
| `rag/pipeline.py` | Wires it together |
| `eval/` | Sample knowledge base, questions, evaluation script |
| `Dockerfile`, `docker-compose.yml` | Container image (app + embedding model + Hebrew OCR) and how to run it |
| `tests/` | Fast tests: Hebrew reading order, tokenization, loading, chunking, images, Confluence sync against a fake server (`python -m unittest discover tests`) |

## Setup

1. Python 3.11 and [Ollama](https://ollama.com) (or access to an OpenAI-compatible LLM endpoint).
2. Install:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ollama pull gemma3:4b
   ```
3. `cp .env.example .env` and set `ADMIN_PASSWORD` (the admin page stays locked without it). The other defaults work with local Ollama.
4. Run:
   ```bash
   streamlit run app.py
   ```
   The first start downloads the embedding model and the reranker from Hugging Face (about 1.2 GB each).

To load a whole folder of documents:
```bash
python ingest.py path/to/folder
```

### Reading text in images (optional, recommended)

Small vision models misread Hebrew and error codes in screenshots, and OCR doesn't. Install Tesseract with the Hebrew model, then restart the app. The admin page's System tab shows `OCR (heb+eng)` when it is found.
```bash
brew install tesseract
curl -L -o "$(brew --prefix)/share/tessdata/heb.traineddata" https://github.com/tesseract-ocr/tessdata_best/raw/main/heb.traineddata
```
On Debian/Ubuntu (and in a Docker image) it is `apt-get install tesseract-ocr tesseract-ocr-heb`. Images indexed before OCR was installed are read again when they are re-indexed or re-synced.

## Connecting Confluence

1. Create an API token:
   - **Confluence Cloud:** at https://id.atlassian.com/manage-profile/security/api-tokens.
   - **Server / Data Center:** in your profile → Personal Access Tokens.

   The token sees exactly what your user sees.
2. On the admin page, open the **Confluence** tab, fill in the connection, click **Test connection** and then **Save**. Or set it in `.env` (and restart):
   ```
   CONFLUENCE_URL=https://<site>.atlassian.net/wiki     # Server: https://confluence.<org>
   CONFLUENCE_USERNAME=<your e-mail>                     # Server: leave empty
   CONFLUENCE_TOKEN=<token>
   CONFLUENCE_SOURCES=IT,https://<site>.atlassian.net/wiki/spaces/OPS/pages/123/Runbooks
   ```
3. In the same tab, list the spaces or page URLs and click **Sync now**.

   Sources are space keys, or page URLs (the page and all its sub-pages). Running Sync again only processes pages whose version changed.
4. To keep the knowledge base current without the UI, run this on a schedule (cron, Windows Task Scheduler):
   ```bash
   python ingest.py --confluence
   ```

Inside an organization with its own certificate authority, set `CONFLUENCE_VERIFY_SSL` to the CA file's path. Images are downloaded only from the Confluence host itself, so the token is never sent anywhere else.

## The admin page

The **Admin** page (top of the app) is where the knowledge base is managed. Sign in with `ADMIN_PASSWORD` from `.env`; without it the page stays locked. After 5 wrong passwords, sign-in is blocked for 5 minutes.

- **Documents:** upload files, filter the list, select rows and remove them, and re-index after changing the embedding model.
- **Confluence:** the connection (URL, user, token, SSL), a connection test, and syncing spaces or page trees.
- **Model & search:** the LLM endpoint, model, API key and temperature (with a test of the endpoint), image reading, passages per answer, keyword and bilingual search, and the suggested questions on the chat screen.
- **System:** the current configuration, and which settings were changed in the app.

What the admin changes is saved in `<KB_DIR>/settings.json` (in Docker: the `alm-chat-data` volume) and applies at once, without a restart. Only changed values are saved, so the rest keeps following `.env`; **Reset to the .env values** on the System tab drops them all. The file can hold tokens, so it is readable by its owner only. Models, device and storage stay in `.env`.

The app has no HTTPS of its own: when you open it to the network, put it behind the organization's reverse proxy (HTTPS) so the password isn't sent in clear text.

## Choosing models for your hardware

| | Laptop (8–16 GB) | GPU server (24–48 GB) | Large GPU (80 GB+) |
|---|---|---|---|
| `EMBEDDING_MODEL` | `microsoft/harrier-oss-v1-0.6b` | `Qwen/Qwen3-Embedding-8B` | `microsoft/harrier-oss-v1-27b` |
| `RERANKER_MODEL` | `Qwen/Qwen3-Reranker-0.6B` | `Qwen/Qwen3-Reranker-4B` | `Qwen/Qwen3-Reranker-8B` |
| `LLM_MODEL` (local) | `gemma3:4b` | Gemma 4 12B/26B | Gemma 4 31B, or the organization's endpoint |

After changing `EMBEDDING_MODEL`, re-index (admin page, Documents tab, or `python ingest.py --reindex`). The original files are kept in `knowledge_base/files/`, so nothing has to be uploaded again. Pick between candidate models by running the evaluation on your own documents.

## Moving to an organizational LLM endpoint

Set these in `.env`, then restart:
```
LLM_BASE_URL=https://<endpoint>/v1
LLM_API_KEY=<key>
LLM_MODEL=<model name>
```
Any server that speaks the OpenAI chat API works: vLLM, LiteLLM, Azure OpenAI, TGI and others. If the endpoint's model can't read images, set `VISION_ENABLED=false`. OCR (if installed) still makes the text in screenshots searchable. `VISION_MODEL` can point at a different, vision-capable model on the same endpoint.

## Running in Docker

The image holds the app, the embedding model and Tesseract with Hebrew, and runs with no Internet access (no Hugging Face downloads, no usage statistics). The LLM is not in the image: it is Ollama on the same computer, or the organization's endpoint. Your `.env` (tokens included) is not copied into the image; it is read when the container starts.

### 1. Build (on a computer with Internet access)

The office PCs are Intel/AMD, so build for `linux/amd64`, also from an Apple-silicon Mac:
```bash
docker buildx build --platform linux/amd64 -t alm-chat:1.0.0 --load .
```
The image is about 3.7 GB. On an M1 Mac this takes a while (the amd64 build runs under emulation), and so does running it there: test it on the target PC.
If the build hangs at `load metadata for docker.io/library/python...`, Docker's login helper is stuck; build with an empty config, since the base image is public: `DOCKER_CONFIG=$(mktemp -d) docker buildx build ...` (macOS: also link `~/.docker/cli-plugins` into that folder).

### 2. Push to Artifactory

Ask IT for the Docker repository's address and how to log in (usually your user and an Artifactory identity token). Then:
```bash
docker login artifactory.example.co.il
docker tag alm-chat:1.0.0 artifactory.example.co.il/docker-local/alm-chat:1.0.0
docker push artifactory.example.co.il/docker-local/alm-chat:1.0.0
```
Replace `artifactory.example.co.il/docker-local` with your repository. Use a new tag (`1.0.1`, …) for each release instead of overwriting one.

Without Artifactory, move the image as a file instead:
```bash
docker save alm-chat:1.0.0 -o alm-chat-1.0.0.tar          # on the build computer
docker load -i alm-chat-1.0.0.tar                          # on the target computer
```

### 3. Run (on the target computer)

You need Docker Desktop, plus Ollama with the model (`ollama pull gemma3:4b`) unless you use the organization's endpoint. Put `docker-compose.yml` and a `.env` (copied from `.env.example`) in one folder. When the image comes from Artifactory, add to `.env`:
```
ALM_CHAT_IMAGE=artifactory.example.co.il/docker-local/alm-chat:1.0.0
```
Then:
```bash
docker compose up -d
```
Open http://localhost:8501. Uploaded documents, the index and the image descriptions are kept in the `alm-chat-data` volume, so they survive restarts and upgrades. To upgrade, change the tag in `.env`, then run `docker compose pull && docker compose up -d`.

Useful commands:
```bash
docker compose logs -f alm-chat                              # logs
docker compose exec alm-chat python ingest.py --confluence   # sync Confluence from the command line
```

Notes:
- `LLM_BASE_URL` must not be `localhost` inside Docker (that is the container itself). Leave it unset for Ollama on the same computer, or set the organization's endpoint.
- For an organizational CA certificate (internal Confluence over HTTPS), mount it, for example `- ./org-ca.pem:/certs/org-ca.pem:ro` under `volumes`, and set `CONFLUENCE_VERIFY_SSL=/certs/org-ca.pem`.
- Memory: give the container at least 4 GB, 6 GB if you run `ingest.py` with `docker compose exec` while the app is open (each process loads its own copy of the embedding model). On Docker Desktop, set it under Settings → Resources.
- The port is open to this computer only (`127.0.0.1:8501`). To let others on the network use it, change it to `"8501:8501"` in `docker-compose.yml`.
- The image is built for the embedding model in `EMBEDDING_MODEL` (default `microsoft/harrier-oss-v1-0.6b`). For another model, build with `--build-arg EMBEDDING_MODEL=<model>` and set the same value in `.env`.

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
- **Images.** A test page (`eval/sample_kb/account-lockout.docx`) has its error code, AUTH-7731, only inside a screenshot. Both the Hebrew and the English question about it retrieve that page first (Hit@1 0.86, MRR 0.90 over all 36 answerable questions, so no loss elsewhere).
- **Adjacent chunks (`NEIGHBOR_CHUNKS`).** They let the Hebrew image question get the fix steps from the next section. Overall, though, the longer passages made gemma3:4b answer "not found" more often (all facts 0.67 vs 0.72), so they're off by default.
- **Since images and Confluence were added,** the "all facts" score went from 0.79 to 0.72. Over the 37 shared questions, 2 answers changed:
  - One changed because the new lockout page competes with the password page on the same topic.
  - One dropped a single fact.
- **Caveat.** This is a small set built from synthetic pages, so one question is about 3 points. Before choosing final models, build a question set from real support tickets.

## Notes

- **Scanned PDFs** have no text layer and need OCR first. They are reported as "No text found".
- **PDF license.** PDF reading uses PyMuPDF, which is AGPL-3.0. If that is a problem for your organization, `rag/loaders.py::_load_pdf` is the only place to change. The reading-order repair in `rag/bidi.py` works with any extractor that gives glyph positions.
- **Data location.** Everything is stored under `knowledge_base/` (see `KB_DIR`): original files, the registry and the vector index. Back up that folder to keep the knowledge base.

## License

This project is for educational purposes.
