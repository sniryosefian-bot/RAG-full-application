"""
Split a document's Markdown into chunks that follow its structure.

- Sections are cut at headings, so a chunk never mixes two topics by accident.
- Long sections are split further on paragraph / line / sentence boundaries.
- Every section is its own chunk, so a chunk is about one problem. Only
  very short sections (under MIN_SECTION_CHARS, e.g. a one-line intro or a
  two-sentence tip) are merged with a neighbour, so no chunk is too small to
  be useful on its own.
- Every chunk records its heading path ("VPN > Error 809") and page, and gets
  an embedding text that starts with the document title and heading path, so
  a chunk that only says "restart the service" still says *which* service.
"""

import re
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.images import strip_markers
from rag.loaders import PAGE_MARKER

HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
# A fenced code block starts/ends with ``` or ~~~; "#" lines inside it are
# comments (shell, properties, YAML), not headings.
FENCE = re.compile(r"^\s*(```|~~~)")
MIN_SECTION_CHARS = 250


@dataclass
class Chunk:
    text: str  # what the LLM and the user see
    section: str  # heading path, e.g. "VPN > Error 809"
    page: int | None
    context: str = ""  # optional LLM-written situating sentence
    index: int = 0
    extra: dict = field(default_factory=dict)

    def embedding_text(self, title):
        header = " > ".join(p for p in (title, self.section) if p)
        parts = [header, self.context, strip_markers(self.text).strip()]
        return "\n\n".join(p for p in parts if p)


@dataclass
class _Section:
    path: list
    heading_line: str
    lines: list  # (text, page)


def _sections(markdown):
    stack = []  # (level, title)
    page = None
    current = _Section([], "", [])
    sections = [current]
    fence = None  # the opening fence while inside a code block
    for raw in markdown.splitlines():
        marker = PAGE_MARKER.match(raw.strip())
        if marker:
            page = int(marker.group(1))
            continue
        opening = FENCE.match(raw)
        if opening and (fence is None or opening.group(1) == fence):
            fence = opening.group(1) if fence is None else None
            current.lines.append((raw, page))
            continue
        heading = None if fence else HEADING.match(raw)
        if heading:
            level, title = len(heading.group(1)), heading.group(2).strip()
            stack = [(l, t) for l, t in stack if l < level] + [(level, title)]
            current = _Section([t for _, t in stack], raw.strip(), [])
            sections.append(current)
            continue
        current.lines.append((raw, page))
    return [s for s in sections if any(t.strip() for t, _ in s.lines) or s.heading_line]


def chunk_markdown(markdown, title, chunk_size=1200, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        keep_separator="end",
    )
    # The document title is usually the first H1; it is already in every
    # chunk's header, so drop it from section paths.
    def section_path(path):
        if path and path[0] == title:
            path = path[1:]
        return " > ".join(path)

    chunks = []
    pending = None  # short sections being merged: [texts, path, page, has_body]

    def flush():
        nonlocal pending
        if pending:
            chunks.append(Chunk("\n\n".join(pending[0]).strip(), pending[1], pending[2]))
        pending = None

    for section in _sections(markdown):
        body = "\n".join(t for t, _ in section.lines).strip()
        first_page = next((p for t, p in section.lines if t.strip()), None)
        path = section_path(section.path)
        if not body and section.heading_line.lstrip("#").strip() == title:
            continue
        heading_text = section.heading_line.lstrip("#").strip()
        # The title is already in every chunk's header; don't repeat it in the text.
        heading_line = section.heading_line if heading_text != title else ""
        text = f"{heading_line}\n{body}".strip() if heading_line else body

        if len(text) <= chunk_size:
            pending_length = len("\n\n".join(pending[0])) if pending else 0
            too_short = pending_length < MIN_SECTION_CHARS or len(text) < MIN_SECTION_CHARS // 2
            # A heading with nothing under it introduces what follows: it opens
            # a new chunk instead of trailing at the end of the previous one.
            opens_next = not body and pending and pending[3]
            if (pending and too_short and not opens_next
                    and pending_length + len(text) + 2 <= chunk_size
                    and _same_topic(pending[1], path)):
                pending[0].append(text)
                # Merged sections share their common heading path. Headings
                # with nothing under them yet ("## Guide", "### Setup") are
                # just the start of this section's path.
                pending[1] = _common_path(pending[1], path) if pending[3] else path
                pending[3] = pending[3] or bool(body)
            else:
                flush()
                pending = [[text], path, first_page, bool(body)]
            continue

        flush()
        # Long section: split the body; repeat the heading line on every piece.
        offsets = _line_offsets(section.lines)
        cursor = 0
        for piece in splitter.split_text(body):
            start = body.find(piece[:40], max(0, cursor - chunk_overlap - 40))
            cursor = start if start >= 0 else cursor
            page = _page_at(offsets, cursor) or first_page
            piece_text = f"{heading_line}\n{piece}".strip() if heading_line else piece
            chunks.append(Chunk(piece_text, path, page))
    flush()

    for i, chunk in enumerate(chunks):
        chunk.index = i
    return [c for c in chunks if c.text.strip()]


def _same_topic(pending_path, path):
    """
    Whether a section may be merged into the pending chunk: only when it stays
    under the pending chunk's parent heading (a sibling, or a child), so the
    merged chunk keeps a heading path that says what it is about. E.g.
    "Setup > Option B" may take "Setup > Option C" but not "Configuration".
    """
    if not pending_path:
        return True
    parent = pending_path.split(" > ")[:-1]
    return path.split(" > ")[: len(parent)] == parent


def _common_path(a, b):
    a_parts, b_parts = a.split(" > "), b.split(" > ")
    common = []
    for x, y in zip(a_parts, b_parts):
        if x != y:
            break
        common.append(x)
    return " > ".join(common)


def _line_offsets(lines):
    """[(char offset in the joined body, page)] for each line."""
    offsets, position = [], 0
    stripped_lead = len("\n".join(t for t, _ in lines)) - len("\n".join(t for t, _ in lines).lstrip())
    for text, page in lines:
        offsets.append((position - stripped_lead, page))
        position += len(text) + 1
    return offsets


def _page_at(offsets, position):
    page = None
    for offset, p in offsets:
        if offset > position:
            break
        page = p if p is not None else page
    return page
