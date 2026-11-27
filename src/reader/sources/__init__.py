"""Turn uploaded files and pasted text into Reader documents.

Each source returns a :class:`src.reader.document.Document`. Other sources
(a URL, GitHub, an API) can be added as more modules here.
"""

from __future__ import annotations

import codecs
from pathlib import PurePosixPath

from src.reader.document import Document, finalize
from src.reader.sources.epub import parse_epub
from src.reader.sources.html import declared_encoding, decode_declared, parse_html
from src.reader.sources.text import parse_text

SUPPORTED_EXTENSIONS = frozenset({".epub", ".txt", ".md", ".markdown", ".html", ".htm", ".xhtml"})


def _stem(filename: str) -> str:
    return PurePosixPath(filename.replace("\\", "/")).stem.replace("_", " ").strip() or "Untitled"


def _utf16_without_bom(data: bytes) -> str | None:
    """The codec of UTF-16 text with no byte-order mark, told by its zero bytes: Latin-script UTF-16 has one in every
    other byte, on the same side, which no 8-bit text or UTF-8 has. Such bytes are also valid UTF-8, with a NUL after
    every letter."""
    sample = data[:4096]
    if len(sample) < 4 or len(sample) % 2:
        return None
    even, odd = sample[0::2].count(0), sample[1::2].count(0)
    half = len(sample) // 2
    if odd >= half * 0.4 and even <= half * 0.05:
        return "utf-16-le"
    if even >= half * 0.4 and odd <= half * 0.05:
        return "utf-16-be"
    return None


def _decode(data: bytes, declared: str | None = None) -> str:
    # UTF-16 with a byte-order mark, or with the zero bytes of Latin-script UTF-16: without either, almost any
    # even-length Windows-1252 text "decodes" as UTF-16 into CJK characters.
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16")
    if codec := _utf16_without_bom(data):
        return data.decode(codec, errors="replace")  # a stray last byte or a lone half is no reason to refuse
    if declared and declared != "utf-8":
        # A page's BOM or charset holds for all of it, as in a browser.
        return decode_declared(data, declared)
    # A page labelled UTF-8 whose bytes contradict that is usually Windows-1252.
    for encoding in filter(None, (declared, "utf-8-sig", "cp1252")):
        try:
            return data.decode(encoding)
        except UnicodeError:
            continue
    return data.decode("latin-1")


def parse_upload(
    filename: str, data: bytes, *, title: str | None = None, max_uncompressed: int, max_chars: int | None = None
) -> Document:
    """Parse an uploaded file by its extension."""
    suffix = PurePosixPath(filename.lower().replace("\\", "/")).suffix
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type {suffix or '(none)'}; use one of {allowed}")
    if suffix == ".epub":
        document = parse_epub(data, max_uncompressed=max_uncompressed, max_chars=max_chars)
    elif suffix in {".html", ".htm", ".xhtml"}:
        document = parse_html(_decode(data, declared_encoding(data)))
    else:
        document = parse_text(_decode(data), markdown=suffix in {".md", ".markdown"})
    if title:
        document.title = title
    return finalize(document, _stem(filename))


def parse_pasted(text: str, *, title: str | None = None) -> Document:
    """Parse pasted text; Markdown headings and lists are understood."""
    document = parse_text(text, markdown=True)
    if title:
        document.title = title
    return finalize(document, "Pasted text")
