"""
Images inside documents (screenshots of error dialogs, settings screens...).

Loaders put a marker line "[[image:<id>]]" where an image appears and hand
over the image bytes. At indexing time each image gets a description that goes
into the chunk right after the marker, so the image can be found by search and
the answering LLM can use it. The UI shows the image itself in place of the
marker. The description has two parts:
- the exact text in the image, read by Tesseract OCR when it is installed
  (small vision models misread Hebrew and error codes; OCR doesn't);
- what the image shows, written by a vision-capable LLM.
Either part works without the other: with OCR alone (e.g. an endpoint whose
model can't see images) the text in screenshots is still searchable.

Descriptions are cached by image and model, so re-indexing or re-syncing a
page does not describe the same image twice.
"""

import base64
import hashlib
import io
import json
import re
import shutil
import subprocess
import threading
from functools import lru_cache
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff"}
IMAGE_MARKER = re.compile(r"\[\[image:([0-9a-f]{16}\.(?:png|jpg))\]\]")
# Smaller images are icons, bullets and emoticons, not content.
MIN_SIDE = 40
MIN_AREA = 100 * 100
# Larger images are scaled down; vision models work at ~1000px anyway.
MAX_SIDE = 1600
DECORATIVE = "DECORATIVE"

DESCRIBE_PROMPT = """You are describing an image from the IT knowledge-base document "{title}", so that the \
image can be found by search and used to help an employee solve a technical problem.
{task}
Only describe what is really in the image. If the image is only decorative (a logo, an icon, a picture with \
no technical content), answer with the single word {decorative}.

For context only (this is NOT part of the image), the document text just before the image:
\"\"\"{context}\"\"\""""

TRANSCRIBE_AND_DESCRIBE = """Reply in exactly this format:
Text: <every piece of readable text in the image, exactly as written and in its original language: error \
messages and codes (copy the whole code, e.g. ABC-123), window titles, button labels, menu items, field \
names and values. Do not translate it.>
Shows: <one to three sentences in {language}: which screen, dialog or device it is, what is highlighted or \
marked, and which step it illustrates.>"""

DESCRIBE_WITH_OCR = """OCR has already read this text from the image (it may contain small mistakes):
\"\"\"{ocr}\"\"\"
Reply in exactly this format:
Shows: <one to three sentences in {language}: which screen, dialog or device it is, what is highlighted or \
marked, and which step it illustrates. Quote error codes exactly as they appear in the image.>"""

# Tesseract language codes, in order of preference.
OCR_LANGUAGES = ("heb", "eng")


def prepare_image(data):
    """
    Validate and normalize image bytes. Returns (image_id, bytes) or None for
    images that can't be read (e.g. vector formats) or are too small to matter.
    The id is the content hash, so the same image always gets the same id.
    """
    from PIL import Image

    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception:
        return None
    width, height = image.size
    if min(width, height) < MIN_SIDE or width * height < MIN_AREA:
        return None

    is_jpeg = image.format == "JPEG"
    if max(width, height) > MAX_SIDE:
        image.thumbnail((MAX_SIDE, MAX_SIDE))
    elif image.format in ("PNG", "JPEG"):
        return _image_id(data, "jpg" if is_jpeg else "png"), data

    out = io.BytesIO()
    if is_jpeg:
        image.convert("RGB").save(out, "JPEG", quality=90)
    else:
        if image.mode not in ("RGB", "RGBA", "L", "LA"):
            image = image.convert("RGBA")
        image.save(out, "PNG", optimize=True)
    return _image_id(data, "jpg" if is_jpeg else "png"), out.getvalue()


def _image_id(original_bytes, ext):
    return f"{hashlib.sha256(original_bytes).hexdigest()[:16]}.{ext}"


def marker(image_id):
    return f"[[image:{image_id}]]"


def image_ids(markdown):
    """The ids of the images in a text, in order, without repeats."""
    return list(dict.fromkeys(IMAGE_MARKER.findall(markdown)))


def strip_markers(text, replacement=""):
    return IMAGE_MARKER.sub(replacement, text)


IMAGE_BLOCK = re.compile(r"^\[\[image:[^\]]+\]\]\n((?:>.*(?:\n|$))*)", re.MULTILINE)


def describe_inline(text):
    """
    Image markers and their quoted descriptions as one line, "[Screenshot: ...]",
    which the answering LLM reads as what the image shows, not as steps to copy.
    """
    def block(match):
        description = " ".join(l.lstrip(">").strip() for l in match.group(1).splitlines())
        description = " ".join(description.split())
        return f"[Screenshot: {description}]\n" if description else ""

    return strip_markers(IMAGE_BLOCK.sub(block, text), "[Screenshot]")


def insert_descriptions(markdown, descriptions):
    """
    Put each image's description after its marker. A marker on its own line
    gets a quoted block; a marker inside a line (e.g. a table cell) gets the
    description on the same line. Images without a description keep only the
    marker; decorative ones are removed.
    """
    out = []
    for line in markdown.split("\n"):
        stripped = line.strip()
        alone = IMAGE_MARKER.fullmatch(stripped)
        if alone:
            description = descriptions.get(alone.group(1))
            if description == DECORATIVE:
                continue
            out.append(stripped)
            if description:
                out += ["> " + l if l.strip() else ">" for l in description.splitlines()]
            continue

        def inline(match):
            description = descriptions.get(match.group(1))
            if description == DECORATIVE:
                return ""
            if not description:
                return match.group(0)
            return f"{match.group(0)} ({' '.join(description.split())})"

        out.append(IMAGE_MARKER.sub(inline, line))
    return "\n".join(out)


@lru_cache(maxsize=1)
def ocr_languages():
    """The OCR languages Tesseract has installed ("heb+eng"), or "" without Tesseract."""
    if not shutil.which("tesseract"):
        return ""
    try:
        listed = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, timeout=30)
    except Exception:
        return ""
    installed = set(listed.stdout.split())
    return "+".join(l for l in OCR_LANGUAGES if l in installed)


def ocr_text(data):
    """The text Tesseract reads in the image, or "" (no Tesseract, no text, or an error)."""
    languages = ocr_languages()
    if not languages:
        return ""
    from PIL import Image, ImageOps

    # Screenshot text is small; OCR reads it best enlarged, in grayscale.
    image = ImageOps.grayscale(Image.open(io.BytesIO(data)))
    if max(image.size) < 1500:
        image = image.resize((image.width * 2, image.height * 2), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    try:
        result = subprocess.run(
            ["tesseract", "stdin", "stdout", "-l", languages, "--psm", "3"],
            input=buffer.getvalue(), capture_output=True, timeout=120,
        )
    except Exception:
        return ""
    lines = [" ".join(l.split()) for l in result.stdout.decode("utf-8", "replace").splitlines()]
    # Lines with no letter or digit are OCR noise from icons and borders.
    lines = [l for l in lines if re.search(r"[\w\u05D0-\u05EA]{2,}", l)]
    return "\n".join(lines)


class ImageDescriber:
    """
    Describes images: Tesseract OCR for the exact text (when installed) and a
    vision-capable model on the OpenAI-compatible endpoint for the content.
    """

    def __init__(self, settings, cache_path):
        from langchain_openai import ChatOpenAI

        self.model = settings.vision_model or settings.llm_model
        self.use_vision = settings.vision_enabled
        self.llm = ChatOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=self.model,
            temperature=0,
            timeout=300,
            max_retries=1,
        )
        self.cache_path = Path(cache_path)
        self._lock = threading.Lock()
        self._cache = (
            json.loads(self.cache_path.read_text(encoding="utf-8")) if self.cache_path.exists() else {}
        )

    def _key(self, image_id):
        return f"{self.model if self.use_vision else 'no-vision'}|{ocr_languages() or 'no-ocr'}|{image_id}"

    def describe(self, image_id, data, title, context, language):
        """
        The description, or DECORATIVE. Raises when there is nothing to say
        because the vision model failed and OCR found no text.
        """
        key = self._key(image_id)
        if key in self._cache:
            return self._cache[key]

        ocr = ocr_text(data)
        seen, error = "", None
        if self.use_vision:
            try:
                seen = self._look(image_id, data, title, context, language, ocr)
            except Exception as failure:  # e.g. the endpoint's model can't read images
                error = failure
        if seen == DECORATIVE and len(ocr) < 40:
            description = DECORATIVE
        else:
            parts = []
            if ocr:
                parts.append("Text (OCR): " + ocr)
            if seen and seen != DECORATIVE:
                parts.append(seen)
            description = "\n".join(parts)
        if not description:
            raise error or ValueError("no text found in the image and vision is off")
        if error is None:  # a description without the vision part is retried next time
            with self._lock:
                self._cache[key] = description
                tmp = self.cache_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self._cache, ensure_ascii=False, indent=1), encoding="utf-8")
                tmp.replace(self.cache_path)
        return description

    def _look(self, image_id, data, title, context, language, ocr):
        mime = "image/jpeg" if image_id.endswith(".jpg") else "image/png"
        task = (DESCRIBE_WITH_OCR.format(ocr=ocr, language=language) if ocr
                else TRANSCRIBE_AND_DESCRIBE.format(language=language))
        prompt = DESCRIBE_PROMPT.format(
            title=title, task=task, context=context.strip()[-400:] or "(none)", decorative=DECORATIVE
        )
        message = {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}},
            ],
        }
        text = self.llm.invoke([message]).content.strip()
        return DECORATIVE if text.strip(" .*\"'").upper() == DECORATIVE else _clean(text)


def _clean(text):
    # Markdown headings inside a description would start new sections in the chunker.
    text = re.sub(r"^\s*#{1,6}\s*", "", text, flags=re.MULTILINE)
    return re.sub(r"\n{2,}", "\n", text).strip()
