"""
Text normalization and tokenization for keyword (BM25) search, tuned for
Hebrew mixed with English.

Hebrew attaches prefixes to words (ו, ה, ב, ל, מ, ש, כ and combinations), so
"במדפסת", "למדפסת" and "המדפסת" would never match "מדפסת" as whole words.
Each Hebrew token is therefore indexed together with its prefix-stripped
variants. English tokens, numbers and error codes are kept whole, plus their
parts (e.g. "vpn.example.co.il" also yields "vpn", "example").
"""

import re
import unicodedata

NIQQUD = re.compile(r"[\u0591-\u05C7]")
FINAL_LETTERS = str.maketrans("ךםןףץ", "כמנפצ")
TOKEN = re.compile(r"[0-9a-z\u05D0-\u05EA]+(?:[._/\\:-][0-9a-z\u05D0-\u05EA]+)*")
PART = re.compile(r"[0-9a-z\u05D0-\u05EA]+")
HEBREW_WORD = re.compile(r"^[\u05D0-\u05EA]+$")

SINGLE_PREFIXES = set("והבלמשכ")
DOUBLE_PREFIXES = {
    "וה", "וב", "ול", "ומ", "וש", "וכ", "שה", "שב", "של", "שמ", "שכ",
    "מה", "כש", "לכ", "בה", "כה", "לה", "מש",
}

STOPWORDS = {
    "של", "את", "על", "עם", "זה", "זו", "זאת", "אם", "או", "גם", "כי", "יש", "אין",
    "הוא", "היא", "הם", "הן", "אני", "אתה", "אנחנו", "מה", "איך", "למה",
    "כל", "רק", "עוד", "כמו", "אחרי", "לפני", "אבל", "אז",
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are", "it", "be",
    "with", "how", "what", "why", "do", "does", "i", "my",
}


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    text = NIQQUD.sub("", text)
    return text.lower().translate(FINAL_LETTERS)


def _hebrew_variants(word):
    variants = [word]
    if len(word) >= 4 and word[0] in SINGLE_PREFIXES:
        variants.append(word[1:])
    if len(word) >= 5 and word[:2] in DOUBLE_PREFIXES:
        variants.append(word[2:])
    return variants


def tokenize(text):
    tokens = []
    for token in TOKEN.findall(normalize(text)):
        parts = PART.findall(token)
        candidates = [token] + (parts if len(parts) > 1 else [])
        for candidate in candidates:
            if candidate in STOPWORDS or len(candidate) < 2:
                continue
            if HEBREW_WORD.match(candidate):
                tokens.extend(v for v in _hebrew_variants(candidate) if v not in STOPWORDS)
            else:
                tokens.append(candidate)
    return tokens
