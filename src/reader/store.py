"""SQLite persistence for Reader documents, positions and rendered audio parts.

Each document is its owner's (src/auth/ownership.py), with its position and parts: every method but the cache's own
upkeep works for the current owner, so another account's document reads as missing. The same book imported by two
accounts is two documents (``content_hash`` is unique per owner).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from uuid import uuid4

from src import storage
from src.auth.ownership import owner_id
from src.live_tts.segmenter import split_sentences
from src.reader.document import Document

SENTENCE_MAX_CHARS = 400
AI_RESULT_SOURCE_TYPE = "assistant"  # the source_type of a book job's result or a saved Ask AI reply

# The Reader has its own connection to studio.db: the renderer thread commits
# often, and sharing the studio connection would mix its commits into other
# features' open transactions. The lock serialises the renderer and handlers.
_lock = threading.RLock()
_conn: sqlite3.Connection | None = None
_conn_path: str | None = None
RECENTLY_PLAYED_S = 300
# The current owner's document ``?``: its id, then the owner, as parameters.
_OWN_DOCUMENT = "SELECT 1 FROM reader_documents WHERE id = ? AND owner_id = ?"


def get_db() -> sqlite3.Connection:
    global _conn, _conn_path
    with _lock:
        path = storage.settings.os_studio_db_path
        if _conn is None or _conn_path != path:
            close()
            _conn = sqlite3.connect(path, check_same_thread=False, timeout=storage.BUSY_TIMEOUT_S)
            _conn.row_factory = sqlite3.Row
            _conn.execute("PRAGMA foreign_keys=ON")
            _conn_path = path
        return _conn


def close() -> None:
    global _conn, _conn_path
    with _lock:
        if _conn is not None:
            _conn.close()
        _conn = None
        _conn_path = None


@contextmanager
def _writing() -> Iterator[sqlite3.Connection]:
    """Hold the Reader connection for one write: commit it, or roll it back on any error.

    A failed write must not stay open: it would keep SQLite's write lock on studio.db, and
    the next Reader commit would save its half-done changes.
    """
    with _lock:
        db = get_db()
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def content_hash(document: Document, *, titled: bool = True) -> str:
    """What makes two documents the same one. An AI result's name is part of it: the same
    answers saved under another title are a document of that name. ``titled=False`` gives the hash without it, which
    AI results saved by earlier versions were stored with."""
    payload = json.dumps(
        [[chapter.title, [[block.kind, block.text] for block in chapter.blocks]] for chapter in document.chapters],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    named = f"\n{document.title}" if titled and document.source_type == AI_RESULT_SOURCE_TYPE else ""
    return hashlib.sha256(f"{document.source_type}\n{payload}{named}".encode("utf-8")).hexdigest()


def _progress_row(row) -> dict | None:
    if row is None:
        return None
    return {
        "block_index": row["block_index"],
        "offset_ms": row["offset_ms"],
        "model": row["model"],
        "voice": row["voice"],
        "speed": row["speed"],
        "updated_at": row["updated_at"],
    }


class ReaderStore:
    def save_document(self, document: Document) -> tuple[str, bool]:
        """Store a parsed document. Returns ``(id, created)``; identical content is reused."""
        digest = content_hash(document)
        document_id = uuid4().hex
        # Sentence splitting is the slow part of a big import; do it before taking the lock.
        chapters, blocks = [], []
        block_index = 0
        for chapter_index, chapter in enumerate(document.chapters):
            chapters.append((document_id, chapter_index, chapter.title, block_index, len(chapter.blocks)))
            for block in chapter.blocks:
                sentences = json.dumps(split_sentences(block.text, SENTENCE_MAX_CHARS))
                blocks.append((document_id, block_index, chapter_index, block.kind, block.text, sentences))
                block_index += 1
        owner = owner_id()
        with _writing() as db:
            existing = db.execute("SELECT id FROM reader_documents WHERE content_hash = ? AND owner_id = ?",
                                  (digest, owner)).fetchone()
            if not existing and document.source_type == AI_RESULT_SOURCE_TYPE:
                # An AI result stored before its title counted: the same one only under the same title.
                existing = db.execute(
                    "SELECT id FROM reader_documents WHERE content_hash = ? AND title = ? AND owner_id = ?",
                    (content_hash(document, titled=False), document.title, owner),
                ).fetchone()
            if existing:
                return existing["id"], False
            now = _now_iso()
            db.execute(
                "INSERT INTO reader_documents (id, owner_id, title, author, source_type, content_hash, char_count, created_at, updated_at, meta_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (document_id, owner, document.title, document.author, document.source_type, digest, document.char_count, now, now, "{}"),
            )
            db.executemany(
                "INSERT INTO reader_chapters (document_id, chapter_index, title, first_block, block_count) VALUES (?, ?, ?, ?, ?)",
                chapters,
            )
            db.executemany(
                "INSERT INTO reader_blocks (document_id, block_index, chapter_index, kind, text, sentences_json) VALUES (?, ?, ?, ?, ?, ?)",
                blocks,
            )
            return document_id, True

    def _summary(self, db, row) -> dict:
        counts = db.execute(
            "SELECT COUNT(*) AS chapters, COALESCE(SUM(block_count), 0) AS blocks FROM reader_chapters WHERE document_id = ?",
            (row["id"],),
        ).fetchone()
        progress = db.execute("SELECT * FROM reader_progress WHERE document_id = ?", (row["id"],)).fetchone()
        return {
            "id": row["id"],
            "title": row["title"],
            "author": row["author"],
            "source_type": row["source_type"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "chapter_count": counts["chapters"],
            "block_count": counts["blocks"],
            "char_count": row["char_count"],
            "progress": _progress_row(progress),
        }

    def list_documents(self) -> list[dict]:
        with _lock:
            db = get_db()
            rows = db.execute("SELECT * FROM reader_documents WHERE owner_id = ? ORDER BY updated_at DESC",
                              (owner_id(),)).fetchall()
            return [self._summary(db, row) for row in rows]

    def get_document(self, document_id: str, *, include_blocks: bool = True) -> dict | None:
        with _lock:
            db = get_db()
            row = db.execute("SELECT * FROM reader_documents WHERE id = ? AND owner_id = ?",
                             (document_id, owner_id())).fetchone()
            if row is None:
                return None
            document = self._summary(db, row)
            document["chapters"] = [
                {"index": r["chapter_index"], "title": r["title"], "first_block": r["first_block"], "block_count": r["block_count"]}
                for r in db.execute(
                    "SELECT * FROM reader_chapters WHERE document_id = ? ORDER BY chapter_index", (document_id,)
                )
            ]
            if include_blocks:
                document["blocks"] = [
                    {
                        "index": r["block_index"],
                        "chapter_index": r["chapter_index"],
                        "kind": r["kind"],
                        "text": r["text"],
                        "sentences": json.loads(r["sentences_json"]),
                    }
                    for r in db.execute(
                        "SELECT * FROM reader_blocks WHERE document_id = ? ORDER BY block_index", (document_id,)
                    )
                ]
            return document

    def get_blocks(self, document_id: str, first: int, last: int) -> list[dict]:
        with _lock:
            rows = get_db().execute(
                "SELECT * FROM reader_blocks WHERE document_id = ? AND block_index BETWEEN ? AND ? "
                f"AND EXISTS ({_OWN_DOCUMENT}) ORDER BY block_index",
                (document_id, first, last, document_id, owner_id()),
            ).fetchall()
        return [
            {
                "index": r["block_index"],
                "chapter_index": r["chapter_index"],
                "kind": r["kind"],
                "text": r["text"],
                "sentences": json.loads(r["sentences_json"]),
            }
            for r in rows
        ]

    def outline(self, document_id: str) -> list[tuple[int, int, int, str]] | None:
        """Return ``(block_index, chapter_index, char_count, kind)`` per block, or None if missing."""
        with _lock:
            db = get_db()
            if db.execute(_OWN_DOCUMENT, (document_id, owner_id())).fetchone() is None:
                return None
            # LENGTH() stops at a NUL. Import strips them; a block that still holds one is sized by its bytes.
            rows = db.execute(
                "SELECT block_index, chapter_index, kind, CASE WHEN INSTR(CAST(text AS BLOB), x'00') > 0 "
                "THEN LENGTH(CAST(text AS BLOB)) ELSE LENGTH(text) END AS chars FROM reader_blocks "
                "WHERE document_id = ? ORDER BY block_index",
                (document_id,),
            ).fetchall()
        return [(r["block_index"], r["chapter_index"], r["chars"], r["kind"]) for r in rows]

    def delete_document(self, document_id: str) -> list[str] | None:
        """Delete a document and its rows. Returns the audio paths to remove, or None if missing."""
        with _writing() as db:
            if db.execute(_OWN_DOCUMENT, (document_id, owner_id())).fetchone() is None:
                return None
            paths = [r["path"] for r in db.execute("SELECT path FROM reader_parts WHERE document_id = ?", (document_id,))]
            db.execute("DELETE FROM reader_documents WHERE id = ?", (document_id,))
            return paths

    def set_progress(self, document_id: str, *, block_index: int, offset_ms: int, model: str | None, voice: str | None, speed: float) -> dict | None:
        with _writing() as db:
            if db.execute(_OWN_DOCUMENT, (document_id, owner_id())).fetchone() is None:
                return None
            blocks = db.execute("SELECT COUNT(*) FROM reader_blocks WHERE document_id = ?", (document_id,)).fetchone()[0]
            # block_index == blocks is the position after the last block: the document was listened to the end.
            if block_index > blocks:
                raise ValueError(f"block_index must be at most {blocks}")
            now = _now_iso()
            db.execute(
                "INSERT INTO reader_progress (document_id, block_index, offset_ms, model, voice, speed, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(document_id) DO UPDATE SET "
                "block_index = excluded.block_index, offset_ms = excluded.offset_ms, model = excluded.model, "
                "voice = excluded.voice, speed = excluded.speed, updated_at = excluded.updated_at",
                (document_id, block_index, offset_ms, model, voice, speed, now),
            )
            db.execute("UPDATE reader_documents SET updated_at = ? WHERE id = ?", (now, document_id))
            return _progress_row(db.execute("SELECT * FROM reader_progress WHERE document_id = ?", (document_id,)).fetchone())

    def remove_owner(self, owner: int) -> tuple[list[str], list[str]]:
        """Delete every document of ``owner`` (its account was deleted), with its position, parts and book jobs.
        Returns the document ids and the audio paths to remove."""
        with _writing() as db:
            ids = [r["id"] for r in db.execute("SELECT id FROM reader_documents WHERE owner_id = ?", (owner,))]
            paths = [r["path"] for r in db.execute(
                "SELECT path FROM reader_parts WHERE document_id IN (SELECT id FROM reader_documents WHERE owner_id = ?)",
                (owner,))]
            db.execute("DELETE FROM assistant_jobs WHERE owner_id = ?", (owner,))
            db.execute("DELETE FROM reader_documents WHERE owner_id = ?", (owner,))
        return ids, paths

    # ── Rendered audio parts ────────────────────────────────────────────────

    def ready_parts(self, document_id: str, model: str, voice: str) -> dict[int, dict]:
        """Ready parts keyed by first block (the longest one wins when several start there)."""
        with _lock:
            rows = get_db().execute(
                "SELECT * FROM reader_parts WHERE document_id = ? AND model = ? AND voice = ? "
                f"AND EXISTS ({_OWN_DOCUMENT}) ORDER BY first_block, last_block",
                (document_id, model, voice, document_id, owner_id()),
            ).fetchall()
        return {r["first_block"]: dict(r) for r in rows}

    def get_part(self, part_id: str, owner: int | None = None) -> dict | None:
        """A part of one of the owner's documents (``owner``'s, or the current owner's)."""
        with _lock:
            row = get_db().execute(
                "SELECT p.* FROM reader_parts p JOIN reader_documents d ON d.id = p.document_id "
                "WHERE p.id = ? AND d.owner_id = ?",
                (part_id, owner_id() if owner is None else owner),
            ).fetchone()
        return dict(row) if row else None

    def document_owner(self, document_id: str) -> int | None:
        """Whose document this is, for the cache's upkeep; None for none."""
        with _lock:
            row = get_db().execute("SELECT owner_id FROM reader_documents WHERE id = ?", (document_id,)).fetchone()
        return None if row is None else row["owner_id"]

    def save_part(self, *, part_id: str, document_id: str, first_block: int, last_block: int, model: str, voice: str,
                  path: str, size: int, duration_ms: int, sentences: list[dict]) -> bool:
        """Record a rendered part; returns False if its document was deleted meanwhile."""
        with _writing() as db:
            if db.execute(_OWN_DOCUMENT, (document_id, owner_id())).fetchone() is None:
                return False
            db.execute(
                "INSERT OR REPLACE INTO reader_parts (id, document_id, first_block, last_block, model, voice, path, bytes, "
                "duration_ms, sentences_json, created_at, last_access) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (part_id, document_id, first_block, last_block, model, voice, path, size, duration_ms,
                 json.dumps(sentences), _now_iso(), time.time()),
            )
            return True

    def forget_part(self, part_id: str) -> None:
        with _writing() as db:
            db.execute("DELETE FROM reader_parts WHERE id = ?", (part_id,))

    def part_paths(self) -> dict[str, str]:
        """Every recorded part as ``{id: path}``, for reconciling the cache folder."""
        with _lock:
            return {r["id"]: r["path"] for r in get_db().execute("SELECT id, path FROM reader_parts")}

    def touch_part(self, part_id: str) -> bool:
        """Mark a part as just played; False if it is not (or no longer) recorded."""
        with _writing() as db:
            touched = db.execute("UPDATE reader_parts SET last_access = ? WHERE id = ?", (time.time(), part_id)).rowcount
            return touched > 0

    def prune_parts(self, max_bytes: int, keep: set[str]) -> list[str]:
        """Forget least recently used parts until the total fits; returns their paths.

        Parts in ``keep`` and parts played in the last few minutes (the one a
        listener is on right now) are never removed.
        """
        with _writing() as db:
            total = db.execute("SELECT COALESCE(SUM(bytes), 0) FROM reader_parts").fetchone()[0]
            if total <= max_bytes:
                return []
            removed: list[str] = []
            recent = time.time() - RECENTLY_PLAYED_S
            rows = db.execute("SELECT id, path, bytes, last_access FROM reader_parts ORDER BY last_access").fetchall()
            for row in rows:
                if total <= max_bytes or row["last_access"] >= recent:
                    break
                if row["id"] in keep:
                    continue
                db.execute("DELETE FROM reader_parts WHERE id = ?", (row["id"],))
                removed.append(row["path"])
                total -= row["bytes"]
            return removed
