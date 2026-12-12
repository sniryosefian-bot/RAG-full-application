"""
Turn uploaded files into Markdown with headings, so chunks can follow the
document's structure. Supported: PDF, Word (.docx), HTML, Markdown, text,
and image files.

PDF pages are marked with a "[[page:N]]" line so chunks keep their page number.
Images inside documents become "[[image:<id>]]" lines (see rag/images.py);
their bytes are returned alongside the Markdown.
"""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from rag.bidi import line_is_rtl, mostly_hebrew, visual_glyphs_to_text, visual_to_logical
from rag.images import IMAGE_EXTENSIONS, marker, prepare_image

TEXT_EXTENSIONS = {".pdf", ".docx", ".html", ".htm", ".md", ".markdown", ".txt"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | IMAGE_EXTENSIONS
PAGE_MARKER = re.compile(r"^\[\[page:(\d+)\]\]$")


@dataclass
class LoadedDocument:
    title: str
    markdown: str
    images: dict = field(default_factory=dict)  # image id -> bytes


class _Images:
    """Collects a document's images; add() returns the marker to put in the text."""

    def __init__(self):
        self.found = {}

    def add(self, data):
        prepared = prepare_image(data) if data else None
        if prepared is None:
            return ""
        image_id, normalized = prepared
        self.found[image_id] = normalized
        return marker(image_id)


class UnsupportedFileError(ValueError):
    pass


def load_file(path):
    path = Path(path)
    ext = path.suffix.lower()
    images = _Images()
    if ext == ".pdf":
        markdown = _load_pdf(path, images)
    elif ext == ".docx":
        markdown = _load_docx(path, images)
    elif ext in (".html", ".htm"):
        markdown = _load_html(path, images)
    elif ext in (".md", ".markdown", ".txt"):
        markdown = path.read_text(encoding="utf-8", errors="replace")
    elif ext in IMAGE_EXTENSIONS:
        image_marker = images.add(path.read_bytes())
        if not image_marker:
            raise ValueError("The image can't be read or is too small to contain useful content.")
        markdown = f"# {path.stem}\n\n{image_marker}"
    else:
        raise UnsupportedFileError(f"Unsupported file type: {ext}")

    markdown = unicodedata.normalize("NFKC", markdown).strip()
    content = re.sub(r"\[\[page:\d+\]\]", "", markdown)
    if not content.strip():
        raise ValueError("No text or images found in the file.")
    return LoadedDocument(title=_title_from(markdown, path), markdown=markdown, images=images.found)


def _title_from(markdown, path):
    match = re.search(r"^#\s+(.+)$", markdown, re.MULTILINE)
    return match.group(1).strip() if match else path.stem


# ---------------------------------------------------------------- PDF


def _load_pdf(path, images):
    import pymupdf

    doc = pymupdf.open(path)
    pages = [_page_lines(page) for page in doc]
    page_images = _pdf_images(doc, images)

    all_lines = [l for p in pages for l in p]
    if not all_lines:
        # A scanned PDF: its page images are all there is.
        return "\n".join(
            f"[[page:{n}]]\n" + "\n\n".join(m for _, m in page_images[n - 1]) for n in range(1, len(pages) + 1)
        )
    doc_rtl = mostly_hebrew(" ".join(l["visual"] for l in all_lines))
    left = min(l["x0"] for l in all_lines)
    right = max(l["x1"] for l in all_lines)
    for line in all_lines:
        rtl = line_is_rtl(line["visual"], line["x0"], line["x1"], left, right, doc_rtl)
        line["text"] = visual_to_logical(line["visual"], rtl).strip()

    heading_levels = _pdf_heading_levels(all_lines)
    repeated = _repeated_lines(pages)

    out = []
    for number, lines in enumerate(pages, start=1):
        out.append(f"[[page:{number}]]")
        paragraph, previous = [], None
        waiting = list(page_images[number - 1])  # (top, marker), top to bottom
        for position, line in enumerate(lines):
            while waiting and waiting[0][0] <= line["y0"]:
                _flush_paragraph(out, paragraph)
                out += [waiting.pop(0)[1], ""]
                previous = None
            text = line["text"]
            at_page_edge = position in (0, len(lines) - 1)
            if text in repeated or (at_page_edge and re.fullmatch(r"[\d\s/\-–|]+", text)):
                continue  # running headers/footers and page numbers
            level = heading_levels.get(line["size"])
            if level and len(text) < 150:
                _flush_paragraph(out, paragraph)
                out += ["#" * level + " " + text, ""]
                previous = None
                continue
            if previous is not None and not _continues_paragraph(previous, line, right - left):
                _flush_paragraph(out, paragraph)
            paragraph.append(text)
            previous = line
        _flush_paragraph(out, paragraph)
        out += [m for _, m in waiting for m in (m, "")]
    return "\n".join(out)


def _pdf_images(doc, images):
    """Per page: (top y, marker) of each image, top to bottom. Logos repeated on most pages are left out."""
    placements = []
    for page in doc:
        seen = {}
        for info in page.get_image_info(xrefs=True):
            if info.get("xref") and info["xref"] not in seen:
                seen[info["xref"]] = info["bbox"][1]
        placements.append(seen)

    pages_with = Counter(xref for seen in placements for xref in seen)
    repeated = {x for x, n in pages_with.items() if len(doc) >= 3 and n >= 0.6 * len(doc)}
    markers = {}
    result = []
    for seen in placements:
        page_result = []
        for xref, top in sorted(seen.items(), key=lambda item: item[1]):
            if xref in repeated:
                continue
            if xref not in markers:
                try:
                    markers[xref] = images.add(doc.extract_image(xref)["image"])
                except Exception:
                    markers[xref] = ""
            if markers[xref]:
                page_result.append((top, markers[xref]))
        result.append(page_result)
    return result


def _page_lines(page):
    """
    The page's visual lines, top to bottom. Fragments that share a baseline
    (a list number and its text, table cells in one row) become one line.
    """
    fragments = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["chars"]]
            if not spans:
                continue
            fragments.append({
                "glyphs": [(c["c"], c["bbox"][0], c["bbox"][2]) for s in spans for c in s["chars"]],
                "size": max(spans, key=lambda s: len(s["chars"]))["size"],
                "x0": line["bbox"][0], "x1": line["bbox"][2],
                "y0": line["bbox"][1], "y1": line["bbox"][3],
            })

    merged = []
    for fragment in sorted(fragments, key=lambda f: (f["y0"] + f["y1"]) / 2):
        center = (fragment["y0"] + fragment["y1"]) / 2
        if merged and abs(center - merged[-1]["center"]) < 0.4 * fragment["size"]:
            line = merged[-1]
            line["glyphs"] += fragment["glyphs"]
            line["size"] = max(line["size"], fragment["size"])
            line["x0"], line["x1"] = min(line["x0"], fragment["x0"]), max(line["x1"], fragment["x1"])
            line["y0"], line["y1"] = min(line["y0"], fragment["y0"]), max(line["y1"], fragment["y1"])
        else:
            merged.append({**fragment, "center": center})

    lines = []
    for line in merged:
        visual = visual_glyphs_to_text(line["glyphs"], line["size"])
        if visual.strip():
            lines.append({"visual": visual, "x0": line["x0"], "x1": line["x1"],
                          "y0": line["y0"], "y1": line["y1"], "size": round(line["size"], 1)})
    return lines


LIST_ITEM = re.compile(r"^(?:\d{1,2}[.)]|[•●▪◦\-–*])\s")


def _continues_paragraph(previous, line, text_width):
    """
    True when `line` is the wrapped continuation of `previous`: same font,
    close below it, and `previous` ran (almost) the full width of the text
    area. Short lines (list items, table rows) end their paragraph.
    """
    same_size = abs(previous["size"] - line["size"]) < 0.5
    close = line["y0"] - previous["y1"] < 0.6 * line["size"]
    previous_was_full = previous["x1"] - previous["x0"] >= 0.8 * text_width
    return same_size and close and previous_was_full and not LIST_ITEM.match(line["text"])


def _flush_paragraph(out, paragraph):
    if paragraph:
        out += [" ".join(paragraph), ""]
        paragraph.clear()


def _pdf_heading_levels(lines):
    """Font sizes clearly larger than the body text become heading levels 1-3."""
    weight = Counter()
    for line in lines:
        weight[line["size"]] += len(line["text"])
    body_size = weight.most_common(1)[0][0]
    bigger = sorted({s for s in weight if s >= body_size * 1.15}, reverse=True)
    return {size: min(i + 1, 3) for i, size in enumerate(bigger)}


def _repeated_lines(pages):
    """Lines that appear on most pages are running headers or footers."""
    if len(pages) < 3:
        return set()
    counts = Counter(t for p in pages for t in {l["text"] for l in p})
    return {t for t, n in counts.items() if n >= 0.6 * len(pages)}


# ---------------------------------------------------------------- Word


DOCX_IMAGE_REFS = (
    ".//{http://schemas.openxmlformats.org/drawingml/2006/main}blip"
    "|.//{urn:schemas-microsoft-com:vml}imagedata"
)
RELATIONSHIP_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def _docx_image_markers(element, doc, images):
    markers = []
    for tag in DOCX_IMAGE_REFS.split("|"):
        for ref in element.iterfind(tag):
            rel_id = ref.get(RELATIONSHIP_NS + "embed") or ref.get(RELATIONSHIP_NS + "id")
            part = doc.part.related_parts.get(rel_id) if rel_id else None
            image_marker = images.add(getattr(part, "blob", None)) if part is not None else ""
            if image_marker and image_marker not in markers:
                markers.append(image_marker)
    return markers


def _load_docx(path, images):
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(path)
    out = []
    for element in doc.element.body.iterchildren():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(element, doc)
            text = paragraph.text.strip()
            image_markers = _docx_image_markers(element, doc, images)
            if image_markers:
                if text:
                    out.append(text + "\n")
                out += [f"{m}\n" for m in image_markers]
                continue
            if not text:
                continue
            style = (paragraph.style.name or "") if paragraph.style is not None else ""
            heading = re.search(r"(?:heading|כותרת)\s*(\d)", style, re.IGNORECASE)
            if style.lower() == "title":
                out.append(f"\n# {text}\n")
            elif heading:
                out.append(f"\n{'#' * min(int(heading.group(1)) + 1, 6)} {text}\n")
            elif "list" in style.lower() or paragraph._p.pPr is not None and paragraph._p.pPr.numPr is not None:
                out.append(f"- {text}")
            else:
                out.append(text + "\n")
        elif tag == "tbl":
            out.append(_table_to_markdown([[c.text.strip() for c in row.cells] for row in Table(element, doc).rows]))
    return "\n".join(out)


def _table_to_markdown(rows):
    rows = [[cell.replace("\n", " ").replace("|", "\\|") for cell in row] for row in rows if any(row)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n" + "\n".join(lines) + "\n"


# ---------------------------------------------------------------- HTML


def _load_html(path, images):
    html = path.read_text(encoding="utf-8", errors="replace")
    # A single uploaded HTML file has only its embedded (data:) images.
    markdown = html_to_markdown(html, images, resolve_image=_data_uri_bytes)
    title = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    if title and not re.search(r"^#\s", markdown, re.MULTILINE):
        markdown = f"# {title.group(1).strip()}\n\n{markdown}"
    return markdown


def html_to_markdown(html, images, resolve_image):
    """
    HTML to Markdown. Each <img> is passed to resolve_image(src) -> bytes or
    None; resolved images become markers.
    """
    from markdownify import MarkdownConverter

    class Converter(MarkdownConverter):
        def convert_img(self, el, text, parent_tags):
            src = el.get("src") or el.get("data-image-src") or ""
            try:
                data = resolve_image(src) if src else None
            except Exception:
                data = None
            image_marker = images.add(data)
            if not image_marker:
                return ""
            if parent_tags & {"_inline", "td", "th", "li", "strong", "em", "b", "i", "code"}:
                return f" {image_marker} "
            return f"\n\n{image_marker}\n\n"

    html = re.sub(r"<(script|style|nav|footer)[^>]*>.*?</\1>", "", html, flags=re.DOTALL | re.IGNORECASE)
    markdown = Converter(heading_style="ATX").convert(html)
    return re.sub(r"\n{3,}", "\n\n", markdown)


def _data_uri_bytes(src):
    import base64

    match = re.match(r"data:image/[\w.+-]+;base64,(.+)", src, re.DOTALL)
    return base64.b64decode(match.group(1)) if match else None
