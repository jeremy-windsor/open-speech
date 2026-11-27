"""In-memory shape of an imported document before it is stored."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field

from src.live_tts.segmenter import split_sentences

HEADING = "heading"
PARAGRAPH = "paragraph"

# Longer paragraphs are split at sentences so one block never becomes a huge first part.
MAX_BLOCK_CHARS = 1000
# The document title, the author and each chapter title are cut to this many characters.
MAX_TITLE_CHARS = 200
# Control characters other than white space (NUL, ESC, C1 controls): never spoken, and SQLite's LENGTH() stops at a NUL.
_CONTROL_CHARACTERS = dict.fromkeys(
    code for code in range(0xA0) if unicodedata.category(chr(code)) == "Cc" and not chr(code).isspace()
)

# A letter or digit: a word character that is not "_".
_SPEAKABLE = re.compile(r"[^\W_]", re.UNICODE)
# What import keeps: any word character, "_" included. A rule line of underscores stays a block (it is never spoken),
# as in the documents already in a library, so their content_hash and "Already in your library" hold.
_KEPT_AT_IMPORT = re.compile(r"\w", re.UNICODE)


@dataclass(slots=True)
class Block:
    text: str
    kind: str = PARAGRAPH


@dataclass(slots=True)
class Chapter:
    title: str
    blocks: list[Block] = field(default_factory=list)


@dataclass(slots=True)
class Document:
    title: str
    source_type: str
    chapters: list[Chapter]
    author: str | None = None

    @property
    def char_count(self) -> int:
        return sum(len(block.text) for chapter in self.chapters for block in chapter.blocks)

    @property
    def stored_chars(self) -> int:
        """Every character stored: the text, the title, the author, and each chapter title that isn't the start of
        its own first block (a chapter with no heading is named after its first words)."""
        titles = sum(
            len(chapter.title) for chapter in self.chapters
            if not (chapter.blocks and chapter.blocks[0].text.startswith(chapter.title))
        )
        return self.char_count + len(self.title) + len(self.author or "") + titles


class DocumentTooLongError(ValueError):
    """A document past READER_MAX_DOCUMENT_CHARS, found while it is still being read."""

    def __init__(self, limit: int, message: str | None = None) -> None:
        super().__init__(message or f"Document is longer than the limit of {limit:,} characters")


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_CONTROL_CHARACTERS)).strip()


def is_speakable(text: str) -> bool:
    """True when the text has at least one letter or digit to speak."""
    return bool(_SPEAKABLE.search(text))


def spoken_opening(text: str) -> str:
    """Give a paragraph's capitalised first words normal case for speech.

    Books often set a chapter's first word or two in capitals ("MR. BENNET was among").
    Kokoro reads short common words like that fine but spells out longer ones it doesn't
    know, such as names. Only an opening run followed by lowercase text changes, and
    words of one or two letters or without vowels (US, BBC) are left as acronyms.
    """
    body = text.lstrip()
    words = body.split(" ")
    run = 0
    while run < len(words) and words[run].isupper():
        run += 1
    if not run or run == len(words) or not any(c.islower() for c in words[run]):
        return text
    return text[:len(text) - len(body)] + " ".join([_title_word(word) for word in words[:run]] + words[run:])


def _title_word(word: str) -> str:
    letters = [c for c in word if c.isalpha()]
    if len(letters) < 3 or not any(_is_vowel(c) for c in letters):
        return word
    first = next(i for i, c in enumerate(word) if c.isalpha())
    return word[:first + 1] + word[first + 1:].lower()


def _is_vowel(letter: str) -> bool:
    return unicodedata.normalize("NFD", letter)[0].lower() in "aeiouy"


def _split_long(text: str) -> list[str]:
    if len(text) <= MAX_BLOCK_CHARS:
        return [text]
    target = len(text) / math.ceil(len(text) / MAX_BLOCK_CHARS)
    pieces: list[str] = []
    start = previous_end = 0
    for _sentence_start, end in split_sentences(text, MAX_BLOCK_CHARS):
        # Cut before a sentence that would overflow, otherwise once a piece reaches its even share.
        if end - start > MAX_BLOCK_CHARS and previous_end > start:
            pieces.append(text[start:previous_end].strip())
            start = previous_end
        if end - start >= target:
            pieces.append(text[start:end].strip())
            start = end
        previous_end = end
    if text[start:].strip():
        pieces.append(text[start:].strip())
    return pieces


def finalize(document: Document, fallback_title: str) -> Document:
    """Drop empty blocks and chapters, split very long paragraphs and fill in a title."""
    chapters: list[Chapter] = []
    for chapter in document.chapters:
        blocks = [
            Block(piece, block.kind)
            for block in chapter.blocks
            if _KEPT_AT_IMPORT.search(block.text)
            for piece in _split_long(normalize_space(block.text))
        ]
        if blocks:
            chapter_title = normalize_space(chapter.title)[:MAX_TITLE_CHARS] or blocks[0].text[:80]
            chapters.append(Chapter(chapter_title, blocks))
    if not chapters:
        raise ValueError("No readable text found")
    title = normalize_space(document.title or "")
    if not title:
        first = chapters[0].blocks[0]
        title = first.text[:80] if first.kind == HEADING else fallback_title
    return Document(
        title=title[:MAX_TITLE_CHARS] or "Untitled",
        source_type=document.source_type,
        chapters=chapters,
        author=normalize_space(document.author or "")[:MAX_TITLE_CHARS] or None,
    )
