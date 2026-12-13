"""
Fast tests (no models) for Hebrew reading order, tokenization, loading and chunking.

    python -m unittest discover tests
"""

import unittest
from pathlib import Path

from rag.bidi import line_is_rtl, visual_to_logical
from rag.chunking import chunk_markdown
from rag.loaders import load_file
from rag.text import tokenize

SAMPLE_KB = Path(__file__).resolve().parent.parent / "eval" / "sample_kb"


def visual(logical_rtl_line):
    """Simulate how a PDF lays out a right-to-left line: the inverse of what bidi.py undoes."""
    import re

    segments, position = [], 0
    for match in re.finditer(r"[A-Za-z0-9](?:[A-Za-z0-9 ._/\\:@#%+=~&?'\-]*[A-Za-z0-9])?", logical_rtl_line):
        segments.append((logical_rtl_line[position : match.start()], False))
        segments.append((match.group(0), True))
        position = match.end()
    segments.append((logical_rtl_line[position:], False))
    return "".join(text if ltr else text[::-1] for text, ltr in reversed(segments))


class BidiTest(unittest.TestCase):
    def test_hebrew_with_embedded_english_and_numbers(self):
        for line in [
            "אם החיבור ל-VPN נכשל עם שגיאה 809, יש לבדוק שפורט 1723 פתוח.",
            "הריצו את הפקודה ipconfig /flushdns ואז הפעילו מחדש את Cisco AnyConnect (גרסה 4.10 ומעלה).",
            'השגיאה "Can\'t connect to this network"',
            "שלב 2: איפוס הלקוח",
        ]:
            with self.subTest(line=line):
                self.assertEqual(visual_to_logical(visual(line), rtl=True), line)

    def test_number_then_unit(self):
        # In visual order "Mbps 5" looks like "Windows 10"; units are read as number-then-unit.
        self.assertEqual(visual_to_logical("Mbps 5-מ הכומנ", rtl=True), "נמוכה מ-5 Mbps")

    def test_english_line_with_hebrew_phrase(self):
        self.assertEqual(
            visual_to_logical("Error 0x80070005 means access denied – הכימתה דקומל ונפ.", rtl=False),
            "Error 0x80070005 means access denied – פנו למוקד התמיכה.",
        )

    def test_direction_from_alignment(self):
        # Right-aligned line inside a 500pt-wide text area reads right-to-left.
        self.assertTrue(line_is_rtl("Cisco AnyConnect ואז", 300, 550, 50, 550, default_rtl=False))
        # Left-aligned line reads left-to-right.
        self.assertFalse(line_is_rtl("Error 123 פנו למוקד", 50, 300, 50, 550, default_rtl=True))


class TokenizeTest(unittest.TestCase):
    def test_hebrew_prefixes_are_stripped(self):
        tokens = tokenize("במדפסת ולמחשב")
        self.assertIn("מדפסת", tokens)
        self.assertIn("מחשב", tokens)

    def test_codes_and_urls_kept_whole_and_split(self):
        tokens = tokenize("שגיאה 0x87D00607 בכתובת vpn.example.co.il")
        self.assertIn("0x87d00607", tokens)
        self.assertIn("vpn.example.co.il", tokens)
        self.assertIn("example", tokens)

    def test_final_letters_and_niqqud_normalized(self):
        self.assertEqual(tokenize("שָׁלוֹם"), tokenize("שלומ"))


class LoadAndChunkTest(unittest.TestCase):
    def test_pdf_reading_order(self):
        text = load_file(SAMPLE_KB / "wifi.pdf").markdown
        self.assertIn("במשרדים פועלות שתי רשתות: Corp-WiFi לעובדים", text)
        self.assertIn('## השגיאה "Can\'t connect to this network"', text)
        self.assertIn("1. לחצו על סמל הרשת", text)
        self.assertIn("נמוכה מ-5 Mbps", text)
        # Wrapped lines are joined into one paragraph.
        self.assertIn("ולמכשירים פרטיים.", text)

    def test_docx_headings_and_table(self):
        text = load_file(SAMPLE_KB / "outlook.docx").markdown
        self.assertIn("## בנייה מחדש של קובץ OST", text)
        self.assertIn("| גודל קובץ מצורף מרבי | 25MB |", text)

    def test_html_strips_navigation(self):
        text = load_file(SAMPLE_KB / "printers.html").markdown
        self.assertIn("## שגיאה 49.4C02", text)
        self.assertNotIn("דף הבית | מאגר ידע", text)

    def test_chunks_follow_sections(self):
        doc = load_file(SAMPLE_KB / "teams.md")
        chunks = chunk_markdown(doc.markdown, doc.title)
        self.assertEqual([c.section for c in chunks][:2], ["Clearing the Teams cache", "Camera not detected"])
        self.assertTrue(chunks[0].embedding_text(doc.title).startswith("Microsoft Teams Troubleshooting > Clearing"))

    def test_long_section_is_split_with_heading_repeated(self):
        body = "\n\n".join(f"פסקה מספר {i}: " + "טקסט ארוך " * 30 for i in range(8))
        chunks = chunk_markdown(f"# מסמך\n\n## סעיף ארוך\n\n{body}", "מסמך", chunk_size=600, chunk_overlap=50)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(c.text.startswith("## סעיף ארוך") for c in chunks))
        self.assertTrue(all(len(c.text) <= 650 for c in chunks))

    def test_hash_lines_in_code_blocks_are_not_headings(self):
        code = "```\n# project key\nsonar.projectKey=demo\n# sources\nsonar.sources=src\n```"
        markdown = f"# מסמך\n\n## הגדרת קובץ\n\nצור קובץ:\n\n{code}\n\n## סעיף הבא\n\nטקסט."
        chunks = chunk_markdown(markdown, "מסמך")
        setup = next(c for c in chunks if "sonar.projectKey" in c.text)
        self.assertIn("sonar.sources=src", setup.text)
        self.assertFalse(any("project key" in c.section or "sources" in c.section for c in chunks))

    def test_short_section_is_not_merged_into_the_next_topic(self):
        steps = "1. לחץ על Create a local project.\n2. הזן שם ומזהה.\n3. הגדר main."
        markdown = (
            "# מסמך\n\n## מדריך\n\n### הקמת פרויקט\n\n#### אפשרות א\n\n" + "צעד ארוך. " * 40
            + f"\n\n#### אפשרות ב\n\n{steps}\n\n### הגדרת קובץ\n\n" + "פרטים. " * 30
        )
        chunks = chunk_markdown(markdown, "מסמך")
        option_b = next(c for c in chunks if "local project" in c.text)
        self.assertEqual(option_b.section, "מדריך > הקמת פרויקט")
        self.assertNotIn("הגדרת קובץ", option_b.text)


if __name__ == "__main__":
    unittest.main()
