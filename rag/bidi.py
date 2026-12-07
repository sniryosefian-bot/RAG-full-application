"""
Rebuild the logical (reading) order of mixed Hebrew/English text lines
extracted from PDFs.

PDFs store glyphs in whatever order the producing program wrote them, so
the raw character order of a Hebrew line is unreliable (often word-reversed
or split into fragments). Glyph *positions* are reliable, though: sorting a
line's glyphs by their x coordinate gives the true visual order, and from the
visual order the logical order can be rebuilt with the inverse of the Unicode
bidi algorithm for the simple cases that occur in documents.

Which way a line reads (its base direction) cannot be told from the letters
alone: "Run ipconfig /flushdns" inside a Hebrew paragraph and an English
sentence ending in a Hebrew phrase look the same in visual order. The line's
alignment on the page is used instead: Hebrew paragraphs are right-aligned.
"""

import re

HEBREW_CHAR = re.compile(r"[\u0590-\u05FF\uFB1D-\uFB4F]")
LATIN_CHAR = re.compile(r"[A-Za-z]")
SENTENCE_PUNCT = ".:,;!?"

# A left-to-right run inside a right-to-left line: starts and ends with a
# Latin letter or digit and may contain the neutrals that typically appear
# inside commands, versions, paths, URLs and error codes.
LTR_RUN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9 ._/\\:@#%+=~&?'\-]*[A-Za-z0-9])?")

# "5 Mbps" and "Windows 10" look identical in visual order (Latin word, space,
# number), but the bidi algorithm lays them out differently inside Hebrew
# text: a number followed by a unit is two runs, a name followed by a version
# is one. Known units are therefore split back into number-then-unit.
UNIT_THEN_NUMBER = re.compile(r"([A-Za-z]+) (\d[\d.,]*)")
UNITS = {
    "b", "kb", "mb", "gb", "tb", "bps", "kbps", "mbps", "gbps", "hz", "khz", "mhz", "ghz",
    "ms", "sec", "s", "min", "px", "dpi", "w", "v", "mah", "fps",
}

# A right-to-left run inside a left-to-right line.
RTL_RUN = re.compile(
    r"[\u0590-\u05FF\uFB1D-\uFB4F](?:[\u0590-\u05FF\uFB1D-\uFB4F \"'\-]*[\u0590-\u05FF\uFB1D-\uFB4F])?"
)


def has_hebrew(text):
    return bool(HEBREW_CHAR.search(text))


def mostly_hebrew(text):
    return len(HEBREW_CHAR.findall(text)) >= len(LATIN_CHAR.findall(text))


def visual_glyphs_to_text(glyphs, font_size):
    """
    glyphs: list of (char, x0, x1) for one line, in any order.
    Returns the line's text in true left-to-right visual order, with spaces
    inserted wherever the gap between neighbouring glyphs is wide enough.
    """
    glyphs = sorted((g for g in glyphs if not g[0].isspace()), key=lambda g: (g[1] + g[2]) / 2)
    out = []
    prev_x1 = None
    for char, x0, x1 in glyphs:
        if prev_x1 is not None and x0 - prev_x1 > 0.18 * font_size:
            out.append(" ")
        out.append(char)
        prev_x1 = x1
    return "".join(out)


def line_is_rtl(visual, x0, x1, left, right, default_rtl):
    """
    Decide a line's base direction.

    visual: the line in visual order; x0/x1: the line's horizontal extent;
    left/right: the text area's margins; default_rtl: the document's
    dominant direction, used when nothing else decides.
    """
    if not has_hebrew(visual):
        return False
    if not LATIN_CHAR.search(visual):
        return True

    tolerance = max(6.0, 0.03 * (right - left))
    near_left = x0 - left < tolerance
    near_right = right - x1 < tolerance
    if near_right and not near_left:
        return True
    if near_left and not near_right:
        return False

    # Full-width line: trailing sentence punctuation sits on the reading end.
    stripped = visual.strip()
    if stripped and stripped[0] in SENTENCE_PUNCT:
        return True
    if stripped and stripped[-1] in SENTENCE_PUNCT:
        return False
    return default_rtl


def visual_to_logical(visual, rtl):
    """Convert one line of visual-order text to logical (reading) order."""
    if not has_hebrew(visual):
        return visual
    if rtl:
        # Reading right-to-left: take the line's segments from right to left.
        # Left-to-right runs (English, numbers, commands) keep their inner
        # order; everything else is Hebrew or neutral and is reversed.
        segments, position = [], 0
        for match in LTR_RUN.finditer(visual):
            segments.append((visual[position : match.start()], False))
            unit = UNIT_THEN_NUMBER.fullmatch(match.group(0))
            if unit and unit.group(1).lower() in UNITS:
                segments += [(unit.group(1), True), (" ", False), (unit.group(2), True)]
            else:
                segments.append((match.group(0), True))
            position = match.end()
        segments.append((visual[position:], False))
        return "".join(text if is_ltr else text[::-1] for text, is_ltr in reversed(segments))
    # Left-to-right line with embedded Hebrew: only the Hebrew runs are reversed.
    return RTL_RUN.sub(lambda m: m.group(0)[::-1], visual)
