"""
Images in documents and the Confluence sync. No models or network: a fake
embedder, and a local HTTP server that answers like Confluence's REST API.

    python -m unittest discover tests
"""

import base64
import hashlib
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image

from rag.config import Settings
from rag.confluence import ConfluenceClient, ConfluenceError, parse_source, sync
from rag.images import DECORATIVE, IMAGE_MARKER, image_ids, insert_descriptions, prepare_image
from rag.loaders import _Images, html_to_markdown, load_file
from rag.store import KnowledgeBase


def png(width=200, height=120, color=(200, 30, 30)):
    out = io.BytesIO()
    Image.new("RGB", (width, height), color).save(out, "PNG")
    return out.getvalue()


class FakeEmbedder:
    model_name = "fake-embedder"

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)

    @staticmethod
    def _vector(text):
        digest = hashlib.sha256(text.encode()).digest()
        return [b / 255 + 0.01 for b in digest[:16]]


class ImageTests(unittest.TestCase):
    def test_small_and_unreadable_images_are_skipped(self):
        self.assertIsNone(prepare_image(png(16, 16)))
        self.assertIsNone(prepare_image(b"<svg></svg>"))
        image_id, data = prepare_image(png())
        self.assertRegex(image_id, r"^[0-9a-f]{16}\.png$")
        self.assertEqual(data, png())

    def test_large_images_are_scaled_down(self):
        _, data = prepare_image(png(4000, 1000))
        self.assertEqual(max(Image.open(io.BytesIO(data)).size), 1600)

    def test_descriptions_follow_markers(self):
        a, b, c = "0123456789abcdef.png", "1111111111111111.png", "2222222222222222.jpg"
        markdown = f"Step 1\n[[image:{a}]]\n| x | [[image:{b}]] |\n[[image:{c}]]\nEnd"
        result = insert_descriptions(markdown, {a: "Error AUTH-7731\nA login dialog", b: "a button", c: DECORATIVE})
        self.assertIn(f"[[image:{a}]]\n> Error AUTH-7731\n> A login dialog", result)
        self.assertIn(f"| x | [[image:{b}]] (a button) |", result)
        self.assertNotIn(c, result)
        self.assertEqual(image_ids(result), [a, b])

    def test_html_images(self):
        data_uri = "data:image/png;base64," + base64.b64encode(png()).decode()
        html = f'<h1>VPN</h1><p>Click Connect:</p><p><img src="{data_uri}"></p><p><img src="icon.gif"></p>'
        images = _Images()
        markdown = html_to_markdown(html, images, resolve_image=lambda src: png() if src.startswith("data:") else None)
        self.assertEqual(len(images.found), 1)
        self.assertRegex(markdown, r"Click Connect:\s+\[\[image:[0-9a-f]{16}\.png\]\]")

    def test_docx_pdf_and_image_files(self):
        from docx import Document
        from docx.shared import Inches
        import pymupdf

        folder = Path(tempfile.mkdtemp())
        (folder / "shot.png").write_bytes(png())

        doc = Document()
        doc.add_heading("Printer", level=1)
        doc.add_paragraph("If you see this screen:")
        doc.add_picture(str(folder / "shot.png"), width=Inches(2))
        doc.add_paragraph("restart the spooler.")
        doc.save(folder / "printer.docx")
        loaded = load_file(folder / "printer.docx")
        self.assertEqual(len(loaded.images), 1)
        self.assertRegex(loaded.markdown, r"screen:\s+\[\[image:\w+\.png\]\]\s+restart the spooler")

        pdf = pymupdf.open()
        page = pdf.new_page()
        page.insert_text((72, 72), "Before the image", fontsize=11)
        page.insert_image(pymupdf.Rect(72, 100, 272, 220), filename=str(folder / "shot.png"))
        page.insert_text((72, 260), "After the image", fontsize=11)
        pdf.save(folder / "guide.pdf")
        loaded = load_file(folder / "guide.pdf")
        self.assertEqual(len(loaded.images), 1)
        self.assertRegex(loaded.markdown, r"Before the image\s+\[\[image:\w+\.png\]\]\s+After the image")

        loaded = load_file(folder / "shot.png")
        self.assertEqual(loaded.title, "shot")
        self.assertEqual(len(IMAGE_MARKER.findall(loaded.markdown)), 1)


class ParseSourceTests(unittest.TestCase):
    def test_sources(self):
        self.assertEqual(parse_source("IT"), ("space", "IT"))
        self.assertEqual(parse_source("123456"), ("page", "123456"))
        self.assertEqual(parse_source("https://x.atlassian.net/wiki/spaces/IT/pages/98765/VPN+Guide"), ("page", "98765"))
        self.assertEqual(parse_source("https://wiki.corp/pages/viewpage.action?pageId=555"), ("page", "555"))
        self.assertEqual(parse_source("https://x.atlassian.net/wiki/spaces/HELP"), ("space", "HELP"))
        self.assertEqual(parse_source("https://wiki.corp/display/OPS"), ("space", "OPS"))
        with self.assertRaises(ConfluenceError):
            parse_source('IT" or space = "HR')


class FakeConfluence(BaseHTTPRequestHandler):
    """Answers like Confluence Cloud: base /wiki, cursor-style 'next' links relative to the base."""

    pages = {}  # id -> {"title", "version", "html"}
    image = png()
    requests_seen = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        url = urlparse(self.path)
        self.requests_seen.append((url.path, self.headers.get("Authorization", "")))
        if not self.headers.get("Authorization", "").startswith("Basic "):
            return self._send(401, {"message": "unauthorized"})
        if url.path == "/wiki/download/attachments/101/screen.png":
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.end_headers()
            self.wfile.write(self.image)
            return
        if url.path != "/wiki/rest/api/content/search":
            return self._send(404, {})
        query = parse_qs(url.query)
        cql, start = query["cql"][0], int(query.get("start", ["0"])[0])
        if cql.startswith("id in"):
            ids = cql[cql.index("(") + 1 : cql.index(")")].split(",")
            results = [{"id": i, "title": self.pages[i]["title"], "body": {"view": {"value": self.pages[i]["html"]}}}
                       for i in ids if i in self.pages]
            return self._send(200, {"results": results, "_links": {"base": self._base()}})
        results = [
            {"id": i, "title": p["title"], "version": {"number": p["version"]}, "space": {"key": "IT"},
             "_links": {"webui": f"/spaces/IT/pages/{i}"}}
            for i, p in sorted(self.pages.items())
        ]
        page, links = results[start : start + 1], {"base": self._base()}  # one per page: tests pagination
        if start + 1 < len(results):
            links["next"] = f"/rest/api/content/search?cql={query['cql'][0]}&start={start + 1}&limit=1"
        return self._send(200, {"results": page, "_links": links})

    def _base(self):
        return f"http://{self.headers['Host']}/wiki"

    def _send(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)


class ConfluenceSyncTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeConfluence)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}/wiki"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        FakeConfluence.requests_seen.clear()
        FakeConfluence.pages = {
            "101": {"title": "VPN error 809", "version": 1,
                    "html": "<h1>Symptom</h1><p>The error looks like this:</p>"
                            '<p><span class="confluence-embedded-file-wrapper"><img src="/wiki/download/attachments/101/screen.png?version=1"></span></p>'
                            "<h1>Fix</h1><p>Open GlobalProtect and choose the Israel gateway.</p>"
                            '<p><img class="emoticon" src="/wiki/images/icons/emoticons/smile.svg"></p>'},
            "102": {"title": "Printer offline", "version": 3,
                    "html": "<p>Restart the print spooler service and reconnect the printer.</p>"},
            "103": {"title": "Parent page", "version": 1, "html": ""},
        }
        settings = Settings().with_overrides(kb_dir=tempfile.mkdtemp(), image_descriptions=False)
        self.kb = KnowledgeBase(settings, FakeEmbedder())
        self.client = ConfluenceClient(self.base_url, "me@example.com", "token-123")

    def test_wrong_credentials(self):
        client = ConfluenceClient(self.base_url, "", "pat-123")  # Bearer: the fake only accepts Basic
        with self.assertRaisesRegex(ConfluenceError, "401"):
            client.check()

    def test_sync_adds_updates_and_removes(self):
        result = sync(self.kb, self.client, ["IT"])
        self.assertEqual(sorted(result.added), ["Printer offline", "VPN error 809"])
        self.assertEqual(result.empty, 1)
        self.assertEqual(result.failed, [])

        docs = {d["page_id"]: d for d in self.kb.documents()}
        self.assertEqual(docs["101"]["url"], f"{self.base_url}/spaces/IT/pages/101")
        self.assertEqual(len(docs["101"]["images"]), 1)
        self.assertIsNotNone(self.kb.image_path(docs["101"]["images"][0]))
        # The emoticon was neither downloaded nor kept.
        self.assertFalse(any("emoticons" in path for path, _ in FakeConfluence.requests_seen))

        chunks = self.kb.collection.get(include=["metadatas", "documents"])
        texts = " ".join(m["text"] for m in chunks["metadatas"])
        self.assertRegex(texts, r"looks like this:\s+\[\[image:\w+\.png\]\]")
        self.assertNotIn("[[image:", " ".join(chunks["documents"]))  # markers aren't embedded
        self.assertTrue(all(m["url"].startswith(self.base_url) for m in chunks["metadatas"]))
        self.assertTrue(texts.count("# VPN error 809") <= 1)

        # Second sync: one page changed, one deleted, nothing else re-indexed.
        FakeConfluence.pages["101"].update(version=2, html="<p>Choose the Europe gateway instead.</p>")
        del FakeConfluence.pages["102"]
        result = sync(self.kb, self.client, ["IT"])
        self.assertEqual(result.updated, ["VPN error 809"])
        self.assertEqual(result.removed, ["Printer offline"])
        self.assertEqual(result.added, [])
        texts = " ".join(m["text"] for m in self.kb.collection.get(include=["metadatas"])["metadatas"])
        self.assertIn("Europe gateway", texts)
        self.assertNotIn("Israel gateway", texts)
        self.assertNotIn("spooler", texts)
        self.assertEqual(list(self.kb.images_dir.iterdir()), [])  # the old screenshot is no longer used

        result = sync(self.kb, self.client, ["IT"])
        self.assertEqual((result.unchanged, result.added, result.updated), (1, [], []))


if __name__ == "__main__":
    unittest.main()
