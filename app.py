"""
Troubleshooting assistant over the organization's knowledge base.

Streamlit UI on top of the `rag` package:
- a persistent, multi-document knowledge base (PDF, Word, HTML, Markdown, text)
- hybrid search (meaning + exact keywords) with a reranker
- conversation memory, streamed answers with numbered citations
- Hebrew and English, right-to-left aware

Run with:  streamlit run app.py
Settings (models, LLM endpoint, ...) come from environment variables / .env;
see .env.example.
"""

import re
import tempfile
from pathlib import Path

import streamlit as st

from rag.config import Settings
from rag.llm import question_language
from rag.loaders import SUPPORTED_EXTENSIONS
from rag.pipeline import Assistant

st.set_page_config(page_title="Troubleshooting Assistant", page_icon="🛠️", layout="wide")

# Each paragraph takes its direction from its own first letters, so Hebrew
# answers read right-to-left and English ones left-to-right, also when mixed.
st.markdown(
    """
    <style>
    [data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] h1, [data-testid="stChatMessage"] h2, [data-testid="stChatMessage"] h3,
    [data-testid="stExpander"] p, [data-testid="stSidebar"] p, [data-testid="stSidebar"] li,
    [data-testid="stChatInput"] textarea, .stCaption {
        unicode-bidi: plaintext;
        text-align: start;
    }
    [data-testid="stChatMessage"] ol, [data-testid="stChatMessage"] ul { padding-inline-start: 1.5em; }
    [data-testid="stChatMessage"] code { direction: ltr; unicode-bidi: isolate; }
    /* Containers keyed "rtl-..." hold Hebrew content: lists and alignment run right-to-left. */
    [class*="st-key-rtl-"] { direction: rtl; }
    [class*="st-key-ltr-"] { direction: ltr; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading models… (the first run takes a minute)")
def get_assistant():
    return Assistant(Settings())


def add_uploads(assistant, uploads):
    progress = st.progress(0.0)
    status = st.empty()
    for n, upload in enumerate(uploads):
        suffix = Path(upload.name).suffix
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(upload.getvalue())
            tmp_path = Path(tmp.name)

        def report(message, fraction, n=n, name=upload.name):
            status.caption(f"{name}: {message}")
            progress.progress(min(1.0, (n + fraction) / len(uploads)))

        try:
            _, is_new = assistant.add_file(tmp_path, upload.name, progress=report)
            if is_new:
                st.success(f"Added: {upload.name}")
            else:
                st.info(f"Already in the knowledge base: {upload.name}")
        except Exception as error:  # show the reason and continue with the next file
            st.error(f"{upload.name}: {error}")
        finally:
            tmp_path.unlink(missing_ok=True)
    progress.empty()
    status.empty()


RLM = "\u200f"  # invisible right-to-left mark


def direction(text):
    return "rtl" if question_language(text) == "Hebrew" else "ltr"


def anchor_citations(text):
    """
    In Hebrew text, a citation right after an English word ("ל-GlobalProtect. [1]")
    gets pulled into the English run by the bidi algorithm and shows up mid-line.
    A right-to-left mark before each "[" keeps citations with the Hebrew text.
    """
    return text.replace("[", RLM + "[")


def show_markdown(text, key):
    """Markdown in a container whose direction follows the text's language."""
    rtl = direction(text) == "rtl"
    with st.container(key=f"{'rtl' if rtl else 'ltr'}-{key}"):
        st.markdown(anchor_citations(text) if rtl else text)


def render_sources(passages, search_queries=None, show_scores=False, key="sources"):
    if not passages:
        return
    with st.expander(f"📖 Sources ({len(passages)})"):
        if search_queries:
            st.caption("Searched for: " + " · ".join(search_queries))
        for n, p in enumerate(passages, start=1):
            location = " › ".join(x for x in (p["title"], p["section"]) if x)
            page = f" · page {p['page']}" if p.get("page") else ""
            # Reranker scores are probabilities; without it the score is an internal rank value.
            score = f" · relevance {p['score']:.2f}" if show_scores else ""
            # Passage headings become bold lines so they don't dwarf the answer.
            body = re.sub(r"^#{1,6}\s*(.+)$", r"**\1**", p["text"], flags=re.MULTILINE)
            show_markdown(f"**[{n}] {location}**{page}  \n`{p['filename']}`{score}\n\n{body}", f"{key}-{n}")
            st.divider()


def sidebar(assistant):
    kb = assistant.kb
    settings = assistant.settings
    with st.sidebar:
        st.header("📚 Knowledge base")
        with st.form("upload", clear_on_submit=True):
            uploads = st.file_uploader(
                "Add documents",
                type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)],
                accept_multiple_files=True,
            )
            if st.form_submit_button("➕ Add to knowledge base", type="primary") and uploads:
                add_uploads(assistant, uploads)

        # Read after the upload above, so new documents show up right away.
        documents = kb.documents()
        st.caption(f"{len(documents)} documents · {kb.chunk_count()} passages")

        missing = kb.missing_documents()
        if missing:
            st.warning(
                f"{len(missing)} documents aren't indexed with the current embedding model "
                f"({settings.embedding_model}). Re-index to search them."
            )
            if st.button("🔄 Re-index now", type="primary"):
                bar = st.progress(0.0)
                kb.reindex_missing(llm=assistant.precise_llm, progress=lambda m, f: bar.progress(f, text=m))
                st.rerun()

        if documents:
            with st.expander("Documents"):
                for doc in documents:
                    left, right = st.columns([5, 1])
                    left.markdown(f"**{doc['title']}**  \n`{doc['filename']}` · {doc['chunks']} passages")
                    if right.button("🗑️", key=f"del-{doc['doc_id']}", help="Remove from the knowledge base"):
                        kb.delete(doc["doc_id"])
                        st.rerun()

        st.divider()
        if st.button("🧹 New conversation"):
            st.session_state.messages = []
            st.rerun()

        with st.expander("⚙️ Configuration"):
            st.markdown(
                f"- **LLM:** `{settings.llm_model}` at `{settings.llm_base_url}`\n"
                f"- **Embeddings:** `{settings.embedding_model}`\n"
                f"- **Reranker:** `{settings.reranker_model if settings.rerank_enabled else 'off'}`\n"
                f"- **Search:** {'hybrid (meaning + keywords)' if settings.hybrid_search else 'vector only'}"
                f"{', bilingual' if settings.bilingual_search else ''}, "
                f"{settings.candidates_k} candidates → top {settings.top_k}\n"
                f"- **Contextual chunks:** {'on' if settings.contextual_chunks else 'off'}\n"
                f"- **Storage:** `{settings.kb_dir}`"
            )
            st.caption("Change these in the .env file and restart the app.")


def main():
    assistant = get_assistant()
    sidebar(assistant)

    st.title("🛠️ Troubleshooting Assistant")
    st.caption("Ask about a technical problem in Hebrew or English. Answers come only from the knowledge base, with sources.")

    show_scores = assistant.reranker is not None

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if not st.session_state.messages:
        if assistant.kb.chunk_count() == 0:
            st.info("The knowledge base is empty. Add documents from the sidebar to get started.")
        else:
            show_markdown("למשל: ה-VPN לא מתחבר מהבית", "example-he")
            show_markdown("For example: Outlook is stuck on Loading Profile", "example-en")

    for i, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            show_markdown(message["content"], f"message-{i}")
            if message["role"] == "assistant":
                render_sources(message.get("sources"), message.get("search_queries"), show_scores, f"sources-{i}")

    question = st.chat_input("Describe the problem… / תארו את התקלה…")
    if not question:
        return

    if assistant.kb.chunk_count() == 0:
        st.warning("Add documents to the knowledge base first.")
        return

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    with st.chat_message("user"):
        show_markdown(question, "new-question")

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the knowledge base…"):
                result = assistant.ask(question, history)
            rtl = direction(question) == "rtl"
            stream = (anchor_citations(piece) for piece in result.stream) if rtl else result.stream
            with st.container(key=f"{'rtl' if rtl else 'ltr'}-new-answer"):
                answer = st.write_stream(stream)
            answer = answer.replace(RLM, "")  # history and the LLM get the clean text
        except Exception as error:
            st.error(f"Could not get an answer: {error}")
            st.caption(f"Check that the LLM endpoint is reachable: {assistant.settings.llm_base_url}")
            return
        sources = [
            {"title": p.title, "section": p.section, "page": p.page, "filename": p.filename,
             "score": p.score, "text": p.text}
            for p in result.passages
        ]
        render_sources(sources, result.search_queries, show_scores, "new-sources")

    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer, "sources": sources,
         "search_queries": result.search_queries},
    ]


main()
