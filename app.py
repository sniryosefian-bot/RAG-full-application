"""
ALM Chat: a troubleshooting assistant over the organization's knowledge base.

Two pages:
- Chat (everyone): ask in Hebrew or English, streamed answers with numbered
  sources; images in the sources are shown in place.
- Admin (password, ADMIN_PASSWORD): add and remove documents, connect and sync
  Confluence, and change the LLM endpoint and search options. Changes are saved
  in <KB_DIR>/settings.json and apply right away, on top of .env.

Run with:  streamlit run app.py
Settings come from environment variables / .env (see .env.example).
"""

import html
import re
import tempfile
import time
from collections import deque
from pathlib import Path

import requests
import streamlit as st

from rag import confluence
from rag.config import clear_overrides, load_settings, password_matches, read_overrides, save_overrides
from rag.images import IMAGE_MARKER, ocr_languages
from rag.llm import question_language
from rag.loaders import SUPPORTED_EXTENSIONS
from rag.pipeline import Assistant

APP_NAME = "ALM Chat"
st.set_page_config(page_title=APP_NAME, page_icon=":material/support_agent:", layout="wide")

st.markdown(
    """
    <style>
    /* ---------- layout and header ---------- */
    .block-container { padding-top: 3.5rem; }
    footer { visibility: hidden; }
    .app-header { display: flex; align-items: center; gap: 0.9rem; padding-bottom: 1rem;
                  margin-bottom: 1.25rem; border-bottom: 1px solid #E3E8EF; }
    .app-logo { width: 44px; height: 44px; border-radius: 12px; flex: none;
                background: linear-gradient(135deg, #1F4E8C, #3A7BD5); color: #fff;
                display: flex; align-items: center; justify-content: center;
                font-weight: 700; font-size: 0.8rem; letter-spacing: 0.06em; }
    .app-title { font-size: 1.4rem; font-weight: 700; line-height: 1.2; margin: 0; color: #13203A; }
    .app-subtitle { font-size: 0.9rem; color: #5B6B7F; margin: 0.1rem 0 0; }

    /* ---------- empty chat ---------- */
    .welcome { border: 1px solid #E3E8EF; border-radius: 14px; background: #F8FAFD;
               padding: 1.4rem 1.5rem; margin: 0.5rem 0 1rem; }
    .welcome-title { font-size: 1.1rem; font-weight: 600; margin: 0 0 0.3rem; color: #13203A; }
    .welcome-text { color: #5B6B7F; margin: 0; font-size: 0.92rem; }
    .section-label { font-size: 0.78rem; font-weight: 600; text-transform: uppercase;
                     letter-spacing: 0.06em; color: #5B6B7F; margin: 0.75rem 0 0.4rem; }

    /* ---------- sources under an answer ---------- */
    .source-chips { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.6rem 0 0.2rem; }
    .source-chip { display: inline-flex; align-items: center; gap: 0.4rem;
                   max-width: 24rem; border: 1px solid #D6DEEA; background: #F4F7FB; border-radius: 999px;
                   padding-block: 0.15rem; padding-inline: 0.2rem 0.7rem; font-size: 0.8rem; color: #13203A !important;
                   text-decoration: none !important; white-space: nowrap; overflow: hidden;
                   text-overflow: ellipsis; unicode-bidi: plaintext; }
    .source-label { overflow: hidden; text-overflow: ellipsis; min-width: 0; }
    a.source-chip:hover { border-color: #1F4E8C; background: #EAF0F8; }
    .source-num { display: inline-flex; align-items: center; justify-content: center; flex: none;
                  min-width: 1.3rem; height: 1.3rem; border-radius: 999px; background: #1F4E8C;
                  color: #fff; font-size: 0.7rem; font-weight: 700; }

    /* ---------- right-to-left ---------- */
    /* Each paragraph takes its direction from its own first letters, so Hebrew
       reads right-to-left and English left-to-right, also when mixed. */
    [data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] h1, [data-testid="stChatMessage"] h2, [data-testid="stChatMessage"] h3,
    [data-testid="stExpander"] p, [data-testid="stSidebar"] p, [data-testid="stSidebar"] li,
    [data-testid="stChatInput"] textarea, [data-testid="stTextArea"] textarea, .stCaption {
        unicode-bidi: plaintext;
        text-align: start;
    }
    [data-testid="stChatMessage"] ol, [data-testid="stChatMessage"] ul { padding-inline-start: 1.5em; }
    [data-testid="stChatMessage"] code { direction: ltr; unicode-bidi: isolate; }
    /* Lists in an answer grow to their widest code line; keep them in the message, and let
       code blocks scroll sideways. Code always reads left-to-right, also in a Hebrew answer. */
    [data-testid="stChatMessage"] :is(ol, ul, li, [data-testid="stMarkdownPre"], [data-testid="stCode"], pre) {
        max-width: 100%; box-sizing: border-box; }
    [class*="st-key-rtl-"] pre, [class*="st-key-rtl-"] [data-testid="stCode"] { direction: ltr; text-align: left; }
    /* Containers keyed "rtl-..." hold Hebrew content: lists and alignment run right-to-left. */
    [class*="st-key-rtl-"] { direction: rtl; }
    [class*="st-key-ltr-"] { direction: ltr; }
    [data-testid="stExpander"] blockquote { font-size: 0.9em; opacity: 0.85; }
    [class*="st-key-suggest-"] button p { unicode-bidi: plaintext; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading models… (the first run takes a minute)")
def get_assistant():
    return Assistant(load_settings())


def header(title, subtitle):
    st.markdown(
        f'<div class="app-header"><div class="app-logo">ALM</div><div>'
        f'<p class="app-title">{html.escape(title)}</p><p class="app-subtitle">{html.escape(subtitle)}</p>'
        f"</div></div>",
        unsafe_allow_html=True,
    )


# ====================================================================== text direction

RLM = "‏"  # invisible right-to-left mark


def direction(text):
    return "rtl" if question_language(text) == "Hebrew" else "ltr"


def anchor_citations(text):
    """
    In Hebrew text, a citation right after an English word ("ל-GlobalProtect. [1]")
    gets pulled into the English run by the bidi algorithm and shows up mid-line.
    A right-to-left mark before each "[" keeps citations with the Hebrew text.
    """
    return text.replace("[", RLM + "[")


def show_markdown(text, key, rtl=None):
    """Markdown in a container whose direction follows the text's language (or rtl, when given)."""
    rtl = direction(text) == "rtl" if rtl is None else rtl
    with st.container(key=f"{'rtl' if rtl else 'ltr'}-{key}"):
        st.markdown(anchor_citations(text) if rtl else text)


# ====================================================================== chat page

def show_passage(text, kb, key):
    """A passage's Markdown, with the images it refers to shown in place of their markers."""
    pieces = IMAGE_MARKER.split(text)  # text, image id, text, image id, ...
    for i, piece in enumerate(pieces):
        if i % 2 == 0:
            if piece.strip():
                # Keep the line breaks of image descriptions (quoted lines would merge into one paragraph).
                piece = re.sub(r"^(>.*\S)$", r"\1  ", piece.strip(), flags=re.MULTILINE)
                show_markdown(piece, f"{key}-{i}")
        else:
            path = kb.image_path(piece)
            if path:
                st.image(str(path))


def safe_url(url):
    return url if url and re.match(r"https?://", url) else ""


def render_sources(passages, kb, search_queries=None, show_scores=False, key="sources", rtl=False):
    if not passages:
        return
    chips = []
    for n, p in enumerate(passages, start=1):
        # The section's last heading tells apart passages of the same document.
        title = p["title"] or p["filename"]
        section = (p["section"] or "").split(" > ")[-1]
        label = html.escape(f"{title} › {section}" if section and section != title else title)
        tooltip = html.escape(" › ".join(x for x in (p["title"], p["section"]) if x), quote=True)
        url = safe_url(p.get("url"))
        inner = f'<span class="source-num">{n}</span><span class="source-label">{label}</span>'
        if url:
            chips.append(f'<a class="source-chip" href="{html.escape(url, quote=True)}" target="_blank" '
                         f'title="{tooltip}">{inner}</a>')
        else:
            chips.append(f'<span class="source-chip" title="{tooltip}">{inner}</span>')
    flow = ' dir="rtl"' if rtl else ""
    st.markdown(f'<div class="source-chips"{flow}>{"".join(chips)}</div>', unsafe_allow_html=True)

    with st.expander(f"Show the {len(passages)} source passages", icon=":material/menu_book:"):
        if search_queries:
            st.caption("Searched for: " + " · ".join(search_queries))
        for n, p in enumerate(passages, start=1):
            location = " › ".join(x for x in (p["title"], p["section"]) if x)
            if safe_url(p.get("url")):
                location = f"[{location}]({p['url']})"
            page = f" · page {p['page']}" if p.get("page") else ""
            # Reranker scores are probabilities; without it the score is an internal rank value.
            score = f" · relevance {p['score']:.2f}" if show_scores else ""
            # Passage headings become bold lines so they don't dwarf the answer.
            body = re.sub(r"^#{1,6}\s*(.+)$", r"**\1**", p["text"], flags=re.MULTILINE)
            show_passage(f"**[{n}] {location}**{page}  \n`{p['filename']}`{score}\n\n{body}", kb, f"{key}-{n}")
            if n < len(passages):
                st.divider()


def last_update(documents):
    stamps = [d.get("updated_at") or d.get("added_at") for d in documents]
    return max((s for s in stamps if s), default="")


def chat_sidebar(kb):
    with st.sidebar:
        if st.button("New conversation", icon=":material/add_comment:", type="primary", width="stretch"):
            st.session_state.messages = []
            st.rerun()
        documents = kb.documents()
        st.markdown('<p class="section-label">Knowledge base</p>', unsafe_allow_html=True)
        left, right = st.columns(2)
        left.metric("Documents", len(documents))
        right.metric("Passages", kb.chunk_count())
        updated = last_update(documents)
        if updated:
            st.caption(f"Last updated {updated[:16]}")
        st.divider()
        st.caption(
            "Answers come only from the knowledge base, with numbered sources. "
            "Check the source before a step that changes a system."
        )


def welcome(settings, empty_kb):
    st.markdown(
        '<div class="welcome"><p class="welcome-title">How can I help?</p>'
        '<p class="welcome-text">Describe the problem in Hebrew or English: the error message, the system, '
        "and what you already tried. The answer comes from the organization's knowledge base, with sources."
        "</p></div>",
        unsafe_allow_html=True,
    )
    if empty_kb:
        st.info("The knowledge base is still empty. An administrator can add documents on the Admin page.",
                icon=":material/info:")
        return
    # One per line; a literal "\n" also separates them (as written in .env).
    suggestions = [q.strip() for q in re.split(r"\n|\\n", settings.suggested_questions) if q.strip()][:6]
    if suggestions:
        st.markdown('<p class="section-label">Try asking</p>', unsafe_allow_html=True)
        columns = st.columns(min(3, len(suggestions)))
        for i, suggestion in enumerate(suggestions):
            columns[i % len(columns)].button(
                suggestion, key=f"suggest-{i}", width="stretch",
                on_click=lambda q=suggestion: st.session_state.update(pending_question=q),
            )


AVATARS = {"user": ":material/person:", "assistant": ":material/support_agent:"}


CHAT_WIDTH = """
<style>
[data-testid="stMainBlockContainer"], [data-testid="stBottomBlockContainer"] { max-width: 52rem; }
</style>
"""


def chat_page():
    st.markdown(CHAT_WIDTH, unsafe_allow_html=True)  # a readable column; the admin page uses the full width
    assistant = get_assistant()
    kb = assistant.kb
    chat_sidebar(kb)
    header(APP_NAME, "Troubleshooting assistant · Hebrew and English · answers with sources")

    show_scores = assistant.reranker is not None
    if "messages" not in st.session_state:
        st.session_state.messages = []

    question = st.chat_input("Describe the problem… / תארו את התקלה…")
    question = question or st.session_state.pop("pending_question", None)

    if not st.session_state.messages and not question:
        welcome(assistant.settings, kb.chunk_count() == 0)

    question_rtl = False
    for i, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
            if message["role"] == "user":
                question_rtl = direction(message["content"]) == "rtl"
                show_markdown(message["content"], f"message-{i}")
                continue
            # An answer reads in its question's direction: a Hebrew answer full of
            # English commands would otherwise be taken for English.
            show_markdown(message["content"], f"message-{i}", rtl=question_rtl)
            render_sources(message.get("sources"), kb, message.get("search_queries"), show_scores,
                           f"sources-{i}", rtl=question_rtl)

    if not question:
        return
    if kb.chunk_count() == 0:
        st.warning("The knowledge base is empty. An administrator can add documents on the Admin page.")
        return

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    with st.chat_message("user", avatar=AVATARS["user"]):
        show_markdown(question, "new-question")

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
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
            st.caption("The language model may be unreachable. An administrator can check it on the Admin page.")
            return
        sources = [
            {"title": p.title, "section": p.section, "page": p.page, "filename": p.filename,
             "score": p.score, "text": p.text, "url": p.url}
            for p in result.passages
        ]
        render_sources(sources, kb, result.search_queries, show_scores, "new-sources", rtl=rtl)

    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer, "sources": sources,
         "search_queries": result.search_queries},
    ]


# ====================================================================== admin page

MAX_FAILURES = 5
LOCKOUT_SECONDS = 300


@st.cache_resource
def login_failures():
    """Failed sign-in times, shared by all browser sessions (a reload doesn't reset them)."""
    return deque()


def sign_in(settings):
    _, middle, _ = st.columns([1, 1.4, 1])
    with middle, st.form("sign-in"):
        st.markdown("**Administrator sign-in**")
        password = st.text_input("Password", type="password")
        if not st.form_submit_button("Sign in", type="primary", width="stretch"):
            return
        failures, now = login_failures(), time.time()
        while failures and now - failures[0] > LOCKOUT_SECONDS:
            failures.popleft()
        if len(failures) >= MAX_FAILURES:
            st.error("Too many failed attempts. Try again in a few minutes.")
            return
        if password_matches(password, settings.admin_password):
            failures.clear()
            st.session_state.is_admin = True
            st.rerun()
        failures.append(now)
        time.sleep(1)
        st.error("Wrong password.")


def apply_saved_settings(assistant, changes=None):
    """
    Save what changed and use it right away, in every session. Unchanged values
    aren't saved, so they keep following the .env file.
    """
    current = assistant.settings
    changes = {name: value for name, value in (changes or {}).items() if getattr(current, name) != value}
    if changes:
        save_overrides(current.kb_dir, changes)
    assistant.apply_settings(load_settings())
    return changes


def secret_input(label, saved, help=None):
    """Password field that keeps the saved value when left empty."""
    return st.text_input(
        label, type="password", help=help,
        placeholder="Saved. Leave empty to keep it." if saved else "",
    ).strip()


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


def source_label(doc):
    if doc.get("source") == "confluence":
        return f"Confluence · {doc.get('space', '')}".rstrip(" ·")
    return "Upload"


def documents_tab(assistant):
    kb = assistant.kb

    with st.container(border=True):
        st.markdown("**Add documents**")
        with st.form("upload", clear_on_submit=True, border=False):
            uploads = st.file_uploader(
                "PDF, Word, HTML, Markdown, text or images",
                type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)],
                accept_multiple_files=True,
            )
            if st.form_submit_button("Add to knowledge base", icon=":material/upload:", type="primary") and uploads:
                add_uploads(assistant, uploads)

    missing = kb.missing_documents()
    if missing:
        st.warning(
            f"{len(missing)} documents aren't indexed with the current embedding model "
            f"({assistant.settings.embedding_model}), so search can't find them."
        )
        if st.button("Re-index now", icon=":material/refresh:", type="primary"):
            bar = st.progress(0.0)
            kb.reindex_missing(llm=assistant.precise_llm, progress=lambda m, f: bar.progress(f, text=m))
            st.rerun()

    # Read after the upload above, so new documents show up right away.
    documents = kb.documents()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents", len(documents))
    c2.metric("Passages", kb.chunk_count())
    c3.metric("From Confluence", sum(d.get("source") == "confluence" for d in documents))
    c4.metric("Images", sum(len(d.get("images") or []) for d in documents))

    if not documents:
        st.info("No documents yet. Add files above or sync Confluence.")
        return

    query = st.text_input("Filter", placeholder="Title or file name", label_visibility="collapsed",
                          icon=":material/search:")
    shown = [d for d in documents
             if not query or query.lower() in f"{d['title']} {d['filename']}".lower()]
    rows = [
        {
            "Title": d["title"],
            "Source": source_label(d),
            "File": d["filename"] if d.get("source") != "confluence" else "",
            "Passages": d.get("chunks", 0),
            "Images": len(d.get("images") or []),
            "Updated": (d.get("updated_at") or d.get("added_at") or "")[:16],
            "Link": safe_url(d.get("url")),
        }
        for d in shown
    ]
    event = st.dataframe(
        rows, hide_index=True, width="stretch", on_select="rerun", selection_mode="multi-row", key="documents",
        column_config={
            "Title": st.column_config.TextColumn(width="large"),
            "Passages": st.column_config.NumberColumn(width="small"),
            "Images": st.column_config.NumberColumn(width="small"),
            "Link": st.column_config.LinkColumn(display_text="Open", width="small"),
        },
    )
    selected = [shown[i] for i in event.selection.rows if i < len(shown)]
    if not selected:
        st.caption("Select rows to remove documents.")
        return

    confirm = st.session_state.get("confirm_delete") == [d["doc_id"] for d in selected]
    if not confirm:
        if st.button(f"Remove {len(selected)} selected", icon=":material/delete:"):
            st.session_state.confirm_delete = [d["doc_id"] for d in selected]
            st.rerun()
        return
    st.warning(
        f"Remove {len(selected)} documents from the knowledge base? This can't be undone. "
        "Confluence pages come back at the next sync of their space."
    )
    yes, no, _ = st.columns([1, 1, 4])
    if yes.button("Yes, remove", type="primary", width="stretch"):
        for doc in selected:
            kb.delete(doc["doc_id"])
        st.session_state.pop("confirm_delete", None)
        st.session_state.pop("documents", None)  # clear the table selection
        st.rerun()
    if no.button("Cancel", width="stretch"):
        st.session_state.pop("confirm_delete", None)
        st.rerun()


def confluence_tab(assistant):
    settings = assistant.settings
    left, right = st.columns([1, 1], gap="large")

    with left, st.container(border=True):
        st.markdown("**Connection**")
        with st.form("confluence-connection", border=False):
            url = st.text_input(
                "Confluence URL", settings.confluence_url,
                placeholder="https://confluence.example.co.il  or  https://<site>.atlassian.net/wiki",
            )
            username = st.text_input(
                "Username", settings.confluence_username,
                help="Confluence Cloud: your e-mail. Server / Data Center: leave empty (personal access token).",
            )
            token = secret_input("API token / personal access token", settings.confluence_token)
            verify = st.text_input(
                "Verify SSL", settings.confluence_verify_ssl,
                help="true, false, or the path of the organization's CA certificate file.",
            )
            save_col, test_col = st.columns(2)
            save = save_col.form_submit_button("Save", type="primary", width="stretch")
            test = test_col.form_submit_button("Test connection", width="stretch")
        if save or test:
            changes = {"confluence_url": url.strip().rstrip("/"), "confluence_username": username.strip(),
                       "confluence_verify_ssl": verify.strip() or "true"}
            if token:
                changes["confluence_token"] = token
            if test:
                try:
                    confluence.ConfluenceClient.from_settings(settings.with_overrides(**changes)).check()
                    st.success("Connected.", icon=":material/check_circle:")
                except Exception as error:
                    st.error(f"Could not connect: {error}")
            if save:
                if apply_saved_settings(assistant, changes):
                    st.success("Saved.", icon=":material/check_circle:")
                else:
                    st.info("Nothing changed.")
                settings = assistant.settings

    with right, st.container(border=True):
        st.markdown("**Sync**")
        if not confluence.configured(settings):
            st.info("Save a Confluence URL and token first.")
            return
        st.caption(f"`{settings.confluence_url}`")
        with st.form("confluence-sync", border=False):
            sources = st.text_area(
                "Spaces or page URLs",
                value=settings.confluence_sources.replace(",", "\n"),
                help="One per line: a space key (e.g. IT) or the URL of a page (the page and all its sub-pages). "
                     "Saved as the default for scheduled syncs (python ingest.py --confluence).",
                height=120,
            )
            sync = st.form_submit_button("Sync now", icon=":material/sync:", type="primary", width="stretch")
        if sync:
            items = [s.strip() for s in re.split(r"[\n,]", sources) if s.strip()]
            if not items:
                st.warning("Enter at least one space key or page URL.")
                return
            apply_saved_settings(assistant, {"confluence_sources": ",".join(items)})
            bar = st.progress(0.0)
            try:
                result = assistant.sync_confluence(
                    items, progress=lambda message, fraction: bar.progress(min(1.0, fraction), text=message)
                )
            except confluence.ConfluenceError as error:
                bar.empty()
                st.error(str(error))
                return
            bar.empty()
            st.success(f"Synced: {result.summary()}")
            for title, error in result.failed:
                st.error(f"{title}: {error}")
        pages = [d for d in assistant.kb.documents() if d.get("source") == "confluence"]
        if pages:
            st.caption(f"{len(pages)} Confluence pages in the knowledge base · last synced {last_update(pages)[:16]}")


def check_llm(base_url, api_key, model):
    """Ask the endpoint for its models (OpenAI-compatible /models). Returns (ok, message)."""
    try:
        response = requests.get(f"{base_url.rstrip('/')}/models", timeout=10,
                                headers={"Authorization": f"Bearer {api_key}"} if api_key else {})
        response.raise_for_status()
        models = [m.get("id", "") for m in response.json().get("data", [])]
    except Exception as error:
        return False, f"Could not reach {base_url}: {error}"
    if model in models:
        return True, f"Connected. The endpoint serves {model}."
    listed = ", ".join(models[:10]) or "none listed"
    return False, f"Connected, but {model} isn't in the endpoint's models ({listed})."


def model_tab(assistant):
    settings = assistant.settings
    with st.form("model-settings"):
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Language model**")
            st.caption("Any OpenAI-compatible endpoint: Ollama, vLLM, LiteLLM, Azure OpenAI, an org gateway.")
            base_url = st.text_input("Endpoint URL", settings.llm_base_url)
            model = st.text_input("Model", settings.llm_model)
            api_key = secret_input("API key", settings.llm_api_key, help="Ollama ignores it.")
            temperature = st.slider("Temperature", 0.0, 1.0, float(settings.llm_temperature), 0.05,
                                    help="Lower = more literal answers. 0.1 suits troubleshooting.")
            st.markdown("**Images**")
            vision = st.toggle("Describe images with a vision model", settings.vision_enabled,
                               help="OCR always reads the text in images. Turn this off if the model can't see images.")
            vision_model = st.text_input("Vision model", settings.vision_model,
                                         placeholder="Empty = the language model")
        with right:
            st.markdown("**Search**")
            top_k = st.number_input("Passages per answer", 1, 15, int(settings.top_k))
            hybrid = st.toggle("Keyword search too", settings.hybrid_search,
                               help="Adds exact-word matching: helps with error codes and commands.")
            bilingual = st.toggle("Also search the question translated Hebrew ↔ English", settings.bilingual_search,
                                  help="One extra LLM call per question.")
            st.markdown("**Chat screen**")
            suggestions = st.text_area("Suggested questions", settings.suggested_questions, height=140,
                                       help="One per line, shown on the empty chat screen (up to 6).")
        save_col, test_col, _ = st.columns([1, 1, 3])
        save = save_col.form_submit_button("Save", type="primary", width="stretch")
        test = test_col.form_submit_button("Test the model", width="stretch")

    if test:
        ok, message = check_llm(base_url.strip(), api_key or settings.llm_api_key, model.strip())
        (st.success if ok else st.error)(message)
    if save:
        changes = {
            "llm_base_url": base_url.strip(), "llm_model": model.strip(), "llm_temperature": temperature,
            "vision_enabled": vision, "vision_model": vision_model.strip(),
            "top_k": top_k, "hybrid_search": hybrid, "bilingual_search": bilingual,
            "suggested_questions": suggestions.strip(),
        }
        if api_key:
            changes["llm_api_key"] = api_key
        if apply_saved_settings(assistant, changes):
            st.success("Saved. New questions use these settings.", icon=":material/check_circle:")
        else:
            st.info("Nothing changed.")


def image_reading(settings):
    if not settings.image_descriptions:
        return "off"
    parts = [f"OCR ({ocr_languages()})" if ocr_languages() else "no OCR (Tesseract not installed)"]
    if settings.vision_enabled:
        parts.append(f"vision `{settings.vision_model or settings.llm_model}`")
    return " + ".join(parts)


def system_tab(assistant):
    settings = assistant.settings
    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        st.markdown("**Current configuration**")
        st.markdown(
            f"- **LLM:** `{settings.llm_model}` at `{settings.llm_base_url}`\n"
            f"- **Embeddings:** `{settings.embedding_model}` on `{settings.device}`\n"
            f"- **Reranker:** `{settings.reranker_model if settings.rerank_enabled else 'off'}`\n"
            f"- **Search:** {'hybrid (meaning + keywords)' if settings.hybrid_search else 'meaning only'}"
            f"{', bilingual' if settings.bilingual_search else ''}, top {settings.top_k} passages\n"
            f"- **Images:** {image_reading(settings)}\n"
            f"- **Confluence:** {settings.confluence_url or 'not connected'}\n"
            f"- **Storage:** `{settings.kb_dir}`"
        )
        st.caption("Models, device and storage are set in the .env file and need a restart.")
    with right, st.container(border=True):
        st.markdown("**Settings saved in the app**")
        saved = sorted(read_overrides(settings.kb_dir))
        if not saved:
            st.caption("None: everything comes from the .env file.")
            return
        st.caption("These override the .env file: " + ", ".join(f"`{name}`" for name in saved))
        if st.session_state.get("confirm_reset"):
            st.warning("Go back to the .env values? Saved tokens are removed too.")
            yes, no = st.columns(2)
            if yes.button("Yes, reset", type="primary", width="stretch"):
                clear_overrides(settings.kb_dir)
                apply_saved_settings(assistant)
                st.session_state.pop("confirm_reset")
                st.rerun()
            if no.button("Cancel", width="stretch"):
                st.session_state.pop("confirm_reset")
                st.rerun()
        elif st.button("Reset to the .env values", icon=":material/restart_alt:"):
            st.session_state.confirm_reset = True
            st.rerun()


def admin_page():
    assistant = get_assistant()
    settings = assistant.settings
    header("Administration", "Knowledge base, Confluence and model settings")

    if not settings.admin_password:
        st.warning("The admin page is locked: set ADMIN_PASSWORD in the .env file and restart the app.",
                   icon=":material/lock:")
        return
    if not st.session_state.get("is_admin"):
        sign_in(settings)
        return

    with st.sidebar:
        st.caption("Signed in as administrator")
        if st.button("Sign out", icon=":material/logout:", width="stretch"):
            st.session_state.is_admin = False
            st.rerun()

    documents, confluence_, model, system = st.tabs(
        [":material/description: Documents", ":material/hub: Confluence",
         ":material/tune: Model & search", ":material/info: System"]
    )
    with documents:
        documents_tab(assistant)
    with confluence_:
        confluence_tab(assistant)
    with model:
        model_tab(assistant)
    with system:
        system_tab(assistant)


st.navigation(
    [
        st.Page(chat_page, title="Chat", icon=":material/forum:", default=True),
        st.Page(admin_page, title="Admin", icon=":material/admin_panel_settings:", url_path="admin"),
    ],
    position="top",
).run()
