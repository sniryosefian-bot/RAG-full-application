"""
Turn uploaded files into Markdown with headings, so chunks can follow the
document's structure. Supported: PDF, Word (.docx), HTML, Markdown, text.

PDF pages are marked with a "[[page:N]]" line so chunks keep their page number.
"""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rag.bidi import line_is_rtl, mostly_hebrew, visual_glyphs_to_text, visual_to_logical

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".html", ".htm", ".md", ".markdown", ".txt"}
PAGE_MARKER = re.compile(r"^\[\[page:(\d+)\]\]$")


@dataclass
class LoadedDocument:
    title: str
    markdown: str


class UnsupportedFileError(ValueError):
    pass


def load_file(path):
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        markdown = _load_pdf(path)
    elif ext == ".docx":
        markdown = _load_docx(path)
    elif ext in (".html", ".htm"):
        markdown = _load_html(path)
    elif ext in (".md", ".markdown", ".txt"):
        markdown = path.read_text(encoding="utf-8", errors="replace")
    else:
        raise UnsupportedFileError(f"Unsupported file type: {ext}")

    markdown = unicodedata.normalize("NFKC", markdown).strip()
    if not re.sub(r"\[\[page:\d+\]\]", "", markdown).strip():
        raise ValueError(
            "No text found in the file. If it is a scanned PDF, it needs OCR first."
        )
    return LoadedDocument(title=_title_from(markdown, path), markdown=markdown)


def _title_from(markdown, path):
    match = re.search(r"^#\s+(.+)$", markdown, re.MULTILINE)
    return match.group(1).strip() if match else path.stem


# ---------------------------------------------------------------- PDF


def _load_pdf(path):
    import pymupdf

    doc = pymupdf.open(path)
    pages = [_page_lines(page) for page in doc]

    all_lines = [l for p in pages for l in p]
    if not all_lines:
        return ""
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
        for position, line in enumerate(lines):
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
    return "\n".join(out)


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


def _load_docx(path):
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


def _load_html(path):
    from markdownify import markdownify

    html = path.read_text(encoding="utf-8", errors="replace")
    html = re.sub(r"<(script|style|nav|footer)[^>]*>.*?</\1>", "", html, flags=re.DOTALL | re.IGNORECASE)
    markdown = markdownify(html, heading_style="ATX", strip=["img"])
    title = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    if title and not re.search(r"^#\s", markdown, re.MULTILINE):
        markdown = f"# {title.group(1).strip()}\n\n{markdown}"
    return re.sub(r"\n{3,}", "\n\n", markdown)
