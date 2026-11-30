"""Shared storage helpers for studio features."""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import settings

logger = logging.getLogger(__name__)

# How long a studio.db write waits for another connection's write lock before it fails with
# "database is locked". The Reader's own connection (src/reader/store.py) writes a whole
# imported document in one transaction, which holds the lock for seconds; sqlite3's default
# 5 s made other saves fail meanwhile. Both connections wait this long.
BUSY_TIMEOUT_S = 30.0
# The error of a book job that a restart cut off (src/reader/assistant_jobs.py, code "interrupted").
INTERRUPTED_MESSAGE = "The server stopped while the job was running; start it again to finish it"

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None
# Every thread shares one write connection, so they share its open transaction and its prepared
# statements too. Two threads' cursors on it interleave (one gets the other's rows, or rows
# reset under it), and a read from one thread sees, or a commit from it ends, another
# thread's half-written transaction. So every statement on it, and every transaction() block as
# a whole, runs holding this lock. SELECTs outside transaction(), and snapshot() blocks, use the
# read connection below instead (on a connection installed in _conn, this one).
_db_lock = threading.RLock()
_transaction_depth = threading.local()
_shared: StudioConnection | None = None
# The connection get_db() opened and its file; a connection installed in _conn has none.
_opened: tuple[sqlite3.Connection, Path] | None = None
# A second connection for reads outside transaction(): in WAL mode a reader never waits for a writer, so a save
# waiting out another connection's write lock (a Reader import, up to BUSY_TIMEOUT_S) holds up no read. One thread
# at a time uses it, under _read_lock.
_read_lock = threading.RLock()
_reader: sqlite3.Connection | None = None
_reader_for: sqlite3.Connection | None = None
_snapshot = threading.local()


class StudioResult:
    """A statement's rows, fetched in full before the connection was let go, and its counts.

    Reads like the sqlite3 cursor it replaces: fetchone, fetchmany, fetchall and iteration
    consume the rows in order; rowcount, lastrowid and description are the cursor's.
    """

    __slots__ = ("_next", "_rows", "description", "lastrowid", "rowcount")

    def __init__(self, cursor: sqlite3.Cursor) -> None:
        try:
            self._rows = cursor.fetchall()
            self.rowcount = cursor.rowcount
            self.lastrowid = cursor.lastrowid
            self.description = cursor.description
        finally:
            cursor.close()
        self._next = 0

    def fetchone(self) -> Any:
        if self._next >= len(self._rows):
            return None
        self._next += 1
        return self._rows[self._next - 1]

    def fetchmany(self, size: int = 1) -> list:
        rows = self._rows[self._next : self._next + size]
        self._next += len(rows)
        return rows

    def fetchall(self) -> list:
        rows = self._rows[self._next :]
        self._next = len(self._rows)
        return rows

    def __iter__(self) -> StudioResult:
        return self

    def __next__(self) -> Any:
        if self._next >= len(self._rows):
            raise StopIteration
        return self.fetchone()


class StudioConnection:
    """The shared studio.db connection, used by one thread and one statement at a time.

    Outside transaction(), a statement that writes is committed (or, failing, rolled back) at
    once, so the connection is never left mid-transaction for another thread to read or end, and a
    SELECT runs on the read connection, so it never waits behind a write.
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def _run(self, statement: Callable[..., sqlite3.Cursor], *args: Any) -> StudioResult:
        with _db_lock:
            try:
                result = StudioResult(statement(*args))
            except BaseException:
                self._end_stray_transaction(commit=False)
                raise
            self._end_stray_transaction(commit=True)
            return result

    def _end_stray_transaction(self, *, commit: bool) -> None:
        if getattr(_transaction_depth, "value", 0) or not self.connection.in_transaction:
            return
        if not commit:
            self.connection.rollback()
            return
        try:
            self.connection.commit()
        except BaseException:
            self.connection.rollback()
            raise

    def execute(self, sql: str, parameters: Any = ()) -> StudioResult:
        if not getattr(_transaction_depth, "value", 0) and sql.lstrip()[:6].upper() == "SELECT":
            reader = getattr(_snapshot, "reader", None) or _read_connection(self.connection)
            if reader is not None:
                with _read_lock:
                    return StudioResult(reader.execute(sql, parameters))
        return self._run(self.connection.execute, sql, parameters)

    def executemany(self, sql: str, seq_of_parameters: Any) -> StudioResult:
        return self._run(self.connection.executemany, sql, seq_of_parameters)

    def executescript(self, script: str) -> StudioResult:
        return self._run(self.connection.executescript, script)

    def create_function(self, *args: Any, **kwargs: Any) -> None:
        with _db_lock:
            self.connection.create_function(*args, **kwargs)

    def commit(self) -> None:
        with _db_lock:
            self.connection.commit()

    def rollback(self) -> None:
        with _db_lock:
            self.connection.rollback()

    @property
    def in_transaction(self) -> bool:
        return self.connection.in_transaction


def get_db() -> StudioConnection:
    """Return the shared studio.db connection (thread-safe; see StudioConnection)."""
    global _conn, _shared, _opened
    with _lock:
        if _conn is None:
            db_path = Path(settings.os_studio_db_path)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            _conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=BUSY_TIMEOUT_S)
            _opened = (_conn, db_path)
            _conn.row_factory = sqlite3.Row
            _conn.execute("PRAGMA journal_mode=WAL")
            _conn.execute("PRAGMA foreign_keys=ON")
            _register_functions(_conn)
        # Another connection may be installed in _conn.
        if _shared is None or _shared.connection is not _conn:
            _shared = StudioConnection(_conn)
        return _shared


@contextmanager
def transaction() -> Iterator[StudioConnection]:
    """Run one write transaction on the shared connection, alone; commit it or roll it back.

    Every write to studio.db goes through here. No other thread's statement runs until the
    block ends. A nested call joins the outer transaction.
    """
    if getattr(_snapshot, "reader", None) is not None:
        raise RuntimeError("transaction() inside snapshot(): the snapshot's reads would not see its writes")
    with _db_lock:
        db = get_db()
        depth = getattr(_transaction_depth, "value", 0)
        _transaction_depth.value = depth + 1
        try:
            yield db
            if depth == 0:
                db.commit()
        except BaseException:
            if depth == 0:
                db.rollback()
            raise
        finally:
            _transaction_depth.value = depth


def _read_connection(writer: sqlite3.Connection) -> sqlite3.Connection | None:
    """The read connection beside ``writer``, opened on first use; None when ``writer`` isn't the file get_db()
    opened (a connection installed in _conn): reads then share it."""
    global _reader, _reader_for
    with _lock:
        if writer is not _conn or _opened is None or _opened[0] is not writer:
            return None
        if _reader_for is not writer:
            old, _reader, _reader_for = _reader, None, None
            if old is not None:
                old.close()
            reader = sqlite3.connect(str(_opened[1]), check_same_thread=False, timeout=BUSY_TIMEOUT_S)
            reader.row_factory = sqlite3.Row
            reader.execute("PRAGMA query_only=ON")
            _register_functions(reader)
            _reader, _reader_for = reader, writer
        return _reader


@contextmanager
def snapshot() -> Iterator[StudioConnection]:
    """Several reads that together see one state of studio.db: one read transaction on the read connection (or,
    inside transaction() or on a connection installed in _conn, the shared connection held). Nothing writes inside one:
    transaction() refuses to start in it, as its later reads would not see the write."""
    db = get_db()
    if getattr(_snapshot, "reader", None) is not None:
        yield db  # inside another snapshot: its read transaction holds
        return
    reader = None if getattr(_transaction_depth, "value", 0) else _read_connection(db.connection)
    if reader is None:
        with _db_lock:
            yield db
        return
    with _read_lock:
        reader.execute("BEGIN")
        _snapshot.reader = reader
        try:
            yield db
        finally:
            _snapshot.reader = None
            reader.rollback()


def close() -> None:
    """Close the studio.db connections (Windows can't remove the files while they are open)."""
    global _conn, _shared, _reader, _reader_for, _opened
    with _lock:
        for connection in (_reader, _conn):
            if connection is not None:
                connection.close()
        _conn = _shared = _reader = _reader_for = _opened = None


def _contains_casefold(text: str | None, needle: str) -> bool:
    return text is not None and needle in text.casefold()


def _register_functions(db: sqlite3.Connection | StudioConnection) -> None:
    # History search folds case in Python: SQLite's LIKE and lower() fold only ASCII letters.
    db.create_function("os_contains_casefold", 2, _contains_casefold, deterministic=True)


def init_db() -> None:
    """Run all CREATE TABLE IF NOT EXISTS DDL. Called at app startup."""
    with transaction() as db:
        _register_functions(db)  # also for a connection a caller installed itself
        db.executescript(SCHEMA_SQL)
        columns = {row[1] for row in db.execute("PRAGMA table_info(profiles)")}
        if "voice_identity_id" not in columns:
            db.execute("ALTER TABLE profiles ADD COLUMN voice_identity_id TEXT "
                       "REFERENCES voice_identities(id)")
        if "instructions" not in columns:
            db.execute("ALTER TABLE profiles ADD COLUMN instructions TEXT")
        if "options_json" not in columns:
            db.execute("ALTER TABLE profiles ADD COLUMN options_json TEXT")
        db.execute("CREATE INDEX IF NOT EXISTS idx_profiles_voice_identity ON profiles(voice_identity_id)")
        # A book job's block range (migration 8), for a part of a document sent through POST /api/assistant/ask. A
        # studio.db from before has assistant_jobs without the two columns; its jobs keep NULL.
        job_columns = {row[1] for row in db.execute("PRAGMA table_info(assistant_jobs)")}
        for column in ("first_block", "last_block"):
            if column not in job_columns:
                db.execute(f"ALTER TABLE assistant_jobs ADD COLUMN {column} INTEGER")
    _add_owners()
    with transaction() as db:
        for statement in OWNER_INDEXES:
            db.execute(statement)
        from src.voice_identities import migrate_legacy_profiles

        if not db.execute("SELECT 1 FROM schema_migrations WHERE version = 6").fetchone():
            migrate_legacy_profiles(db)
            db.execute("INSERT INTO schema_migrations VALUES (6)")
        # 7: the AI assistant's book jobs (src/reader/assistant_jobs.py). Their tables are in SCHEMA_SQL, so an
        # older studio.db got them above; the version records that it has them.
        if not db.execute("SELECT 1 FROM schema_migrations WHERE version = 7").fetchone():
            db.execute("INSERT INTO schema_migrations VALUES (7)")
        if not db.execute("SELECT 1 FROM schema_migrations WHERE version = 8").fetchone():
            db.execute("INSERT INTO schema_migrations VALUES (8)")
        # A book job still queued or running was cut off by a crash: it fails with the code "interrupted", and
        # starting it again sends only the pieces it hadn't finished. (A clean shutdown does this itself.)
        db.execute(
            "UPDATE assistant_jobs SET status = 'failed', error = 'interrupted', error_message = ?, updated = ? "
            "WHERE status IN ('queued', 'running')",
            (INTERRUPTED_MESSAGE, datetime.now(timezone.utc).isoformat()),
        )


# Migration 9 (accounts own their data): the tables whose names or contents were unique for everyone are rebuilt
# unique per owner, and the others get an owner_id column. Every row from before is marked LEGACY_OWNER; startup then
# gives them to the first admin (claim_legacy_rows, migration 10).
_REBUILT = {
    "voice_identities": (
        "CREATE TABLE voice_identities_new (id TEXT PRIMARY KEY, owner_id INTEGER, name TEXT NOT NULL COLLATE NOCASE, "
        "created_at TEXT NOT NULL, UNIQUE(owner_id, name))",
        ("id", "name", "created_at"),
    ),
    "profiles": (
        "CREATE TABLE profiles_new (id TEXT PRIMARY KEY, owner_id INTEGER, name TEXT NOT NULL, backend TEXT NOT NULL, "
        "model TEXT, voice TEXT NOT NULL, speed REAL NOT NULL DEFAULT 1.0, format TEXT NOT NULL DEFAULT 'mp3', "
        "blend TEXT, reference_audio_id TEXT, voice_identity_id TEXT REFERENCES voice_identities(id), "
        "instructions TEXT, effects_json TEXT, options_json TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, "
        "UNIQUE(owner_id, name))",
        ("id", "name", "backend", "model", "voice", "speed", "format", "blend", "reference_audio_id",
         "voice_identity_id", "instructions", "effects_json", "options_json", "created_at", "updated_at"),
    ),
    "reader_documents": (
        "CREATE TABLE reader_documents_new (id TEXT PRIMARY KEY, owner_id INTEGER, title TEXT NOT NULL, author TEXT, "
        "source_type TEXT NOT NULL, content_hash TEXT NOT NULL, char_count INTEGER NOT NULL, created_at TEXT NOT NULL, "
        "updated_at TEXT NOT NULL, meta_json TEXT, UNIQUE(owner_id, content_hash))",
        ("id", "title", "author", "source_type", "content_hash", "char_count", "created_at", "updated_at",
         "meta_json"),
    ),
}
_OWNED_COLUMN = ("history_entries", "conversations", "compositions", "assistant_jobs")
OWNER_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_history_owner_created ON history_entries(owner_id, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_conversations_owner ON conversations(owner_id, updated_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_compositions_owner ON compositions(owner_id, updated_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_reader_documents_owner ON reader_documents(owner_id, updated_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_assistant_jobs_owner ON assistant_jobs(owner_id, created DESC)",
    "CREATE INDEX IF NOT EXISTS idx_profiles_owner ON profiles(owner_id)",
)
# The tables whose rows startup gives to the first admin: those of LEGACY_OWNER.
OWNED_TABLES = ("history_entries", "conversations", "compositions", "assistant_jobs", "voice_identities", "profiles",
                "reader_documents", "profile_defaults")


def _add_owners() -> None:
    """Migration 9, once: an owner for every saved item. A rebuilt table's rows are copied and counted before its old
    copy goes, and nothing else is dropped."""
    from src.auth.ownership import LEGACY_OWNER

    db = get_db()
    with _db_lock:
        if all("owner_id" in {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
               for table in (*_REBUILT, *_OWNED_COLUMN)):
            return
        connection = db.connection
        if connection.in_transaction:
            connection.commit()
        # A rebuilt table is dropped and its copy renamed in its place: with foreign keys on, dropping
        # reader_documents would delete every chapter, block and position with it.
        connection.execute("PRAGMA foreign_keys=OFF")
        try:
            with transaction() as tx:
                def has_owner(table: str) -> bool:
                    return "owner_id" in {row[1] for row in tx.execute(f"PRAGMA table_info({table})")}

                profile_columns = {row[1] for row in tx.execute("PRAGMA table_info(profiles)")}
                defaults = (
                    [row[0] for row in tx.execute("SELECT id FROM profiles WHERE is_default = 1 LIMIT 1")]
                    if "is_default" in profile_columns else []
                )
                for table, (create, columns) in _REBUILT.items():
                    if has_owner(table):
                        continue
                    names = ", ".join(columns)
                    before = tx.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                    tx.execute(create)
                    tx.execute(f"INSERT INTO {table}_new (owner_id, {names}) SELECT ?, {names} FROM {table}",
                               (LEGACY_OWNER,))
                    if tx.execute(f"SELECT COUNT(*) FROM {table}_new").fetchone()[0] != before:
                        raise RuntimeError(f"Migration 9 would lose rows of {table}")
                    tx.execute(f"DROP TABLE {table}")
                    tx.execute(f"ALTER TABLE {table}_new RENAME TO {table}")
                tx.execute("CREATE INDEX IF NOT EXISTS idx_profiles_voice_identity ON profiles(voice_identity_id)")
                for table in _OWNED_COLUMN:
                    if not has_owner(table):
                        tx.execute(f"ALTER TABLE {table} ADD COLUMN owner_id INTEGER")
                        tx.execute(f"UPDATE {table} SET owner_id = ?", (LEGACY_OWNER,))
                for profile_id in defaults:
                    tx.execute("INSERT OR REPLACE INTO profile_defaults (owner_id, profile_id) VALUES (?, ?)",
                               (LEGACY_OWNER, profile_id))
                broken = tx.execute("PRAGMA foreign_key_check").fetchall()
                if broken:
                    logger.warning("studio.db has %d rows whose reference was already gone; they are kept as they are",
                                   len(broken))
                tx.execute("INSERT OR IGNORE INTO schema_migrations VALUES (9)")
        finally:
            connection.execute("PRAGMA foreign_keys=ON")
    logger.info("studio.db: every saved item now has an owner (migration 9)")


def claim_legacy_rows(owner: int) -> dict[str, int]:
    """Migration 10, once: the rows made before accounts (LEGACY_OWNER) become ``owner``'s. Returns the count of each
    table that had any."""
    from src.auth.ownership import LEGACY_OWNER

    claimed: dict[str, int] = {}
    with transaction() as db:
        if db.execute("SELECT 1 FROM schema_migrations WHERE version = 10").fetchone():
            return claimed
        for table in OWNED_TABLES:
            count = db.execute(f"UPDATE {table} SET owner_id = ? WHERE owner_id = ?", (owner, LEGACY_OWNER)).rowcount
            if count:
                claimed[table] = count
        db.execute("INSERT INTO schema_migrations VALUES (10)")
    return claimed

@contextmanager
def once(version: int):
    """A migration that runs once: the block gets whether ``version`` is new, and the version is recorded when the
    block ends without an error."""
    with transaction() as db:
        first = db.execute("SELECT 1 FROM schema_migrations WHERE version = ?", (version,)).fetchone() is None
        yield first
        if first:
            db.execute("INSERT INTO schema_migrations VALUES (?)", (version,))


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY);

CREATE TABLE IF NOT EXISTS voice_identities (
  id TEXT PRIMARY KEY,
  owner_id INTEGER,
  name TEXT NOT NULL COLLATE NOCASE,
  created_at TEXT NOT NULL,
  UNIQUE(owner_id, name)
);

CREATE TABLE IF NOT EXISTS voice_realizations (
  id TEXT PRIMARY KEY,
  voice_identity_id TEXT NOT NULL REFERENCES voice_identities(id),
  model TEXT NOT NULL,
  voice TEXT NOT NULL,
  reference_audio_id TEXT,
  created_at TEXT NOT NULL,
  UNIQUE(voice_identity_id, model)
);

CREATE TABLE IF NOT EXISTS preset_imports (
  name TEXT PRIMARY KEY COLLATE NOCASE
);

-- The presets imported from TTS_VOICES_CONFIG (or the defaults) as shared ones, by name: each is imported once.
CREATE TABLE IF NOT EXISTS shared_preset_imports (
  name TEXT PRIMARY KEY COLLATE NOCASE
);

CREATE TABLE IF NOT EXISTS profiles (
  id TEXT PRIMARY KEY,
  owner_id INTEGER,
  name TEXT NOT NULL,
  backend TEXT NOT NULL,
  model TEXT,
  voice TEXT NOT NULL,
  speed REAL NOT NULL DEFAULT 1.0,
  format TEXT NOT NULL DEFAULT 'mp3',
  blend TEXT,
  reference_audio_id TEXT,
  voice_identity_id TEXT REFERENCES voice_identities(id),
  instructions TEXT,
  effects_json TEXT,
  options_json TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE(owner_id, name)
);

-- Each account's default preset (its own, or a shared one).
CREATE TABLE IF NOT EXISTS profile_defaults (
  owner_id INTEGER PRIMARY KEY,
  profile_id TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS history_entries (
  id TEXT PRIMARY KEY,
  owner_id INTEGER,
  type TEXT NOT NULL CHECK(type IN ('tts','stt')),
  created_at TEXT NOT NULL,
  model TEXT,
  voice TEXT,
  speed REAL,
  format TEXT,
  text_preview TEXT,
  full_text TEXT,
  input_filename TEXT,
  output_path TEXT,
  output_bytes INTEGER,
  streamed INTEGER NOT NULL DEFAULT 0,
  meta_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_history_type_created ON history_entries(type, created_at DESC);

CREATE TABLE IF NOT EXISTS conversations (
  id TEXT PRIMARY KEY,
  owner_id INTEGER,
  name TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  render_output_path TEXT,
  meta_json TEXT
);

CREATE TABLE IF NOT EXISTS conversation_turns (
  id TEXT PRIMARY KEY,
  conversation_id TEXT NOT NULL,
  turn_index INTEGER NOT NULL,
  speaker TEXT NOT NULL,
  profile_id TEXT,
  text TEXT NOT NULL,
  audio_path TEXT,
  duration_ms INTEGER,
  effects_json TEXT,
  created_at TEXT NOT NULL,
  FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_turns_conv ON conversation_turns(conversation_id, turn_index);

CREATE TABLE IF NOT EXISTS reader_documents (
  id TEXT PRIMARY KEY,
  owner_id INTEGER,
  title TEXT NOT NULL,
  author TEXT,
  source_type TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  char_count INTEGER NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  meta_json TEXT,
  UNIQUE(owner_id, content_hash)
);

CREATE TABLE IF NOT EXISTS reader_chapters (
  document_id TEXT NOT NULL REFERENCES reader_documents(id) ON DELETE CASCADE,
  chapter_index INTEGER NOT NULL,
  title TEXT NOT NULL,
  first_block INTEGER NOT NULL,
  block_count INTEGER NOT NULL,
  PRIMARY KEY (document_id, chapter_index)
);

CREATE TABLE IF NOT EXISTS reader_blocks (
  document_id TEXT NOT NULL REFERENCES reader_documents(id) ON DELETE CASCADE,
  block_index INTEGER NOT NULL,
  chapter_index INTEGER NOT NULL,
  kind TEXT NOT NULL,
  text TEXT NOT NULL,
  sentences_json TEXT NOT NULL,
  PRIMARY KEY (document_id, block_index)
);

CREATE TABLE IF NOT EXISTS reader_progress (
  document_id TEXT PRIMARY KEY REFERENCES reader_documents(id) ON DELETE CASCADE,
  block_index INTEGER NOT NULL,
  offset_ms INTEGER NOT NULL DEFAULT 0,
  model TEXT,
  voice TEXT,
  speed REAL NOT NULL DEFAULT 1.0,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reader_parts (
  id TEXT PRIMARY KEY,
  document_id TEXT NOT NULL REFERENCES reader_documents(id) ON DELETE CASCADE,
  first_block INTEGER NOT NULL,
  last_block INTEGER NOT NULL,
  model TEXT NOT NULL,
  voice TEXT NOT NULL,
  path TEXT NOT NULL,
  bytes INTEGER NOT NULL,
  duration_ms INTEGER NOT NULL,
  sentences_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  last_access REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reader_parts_start ON reader_parts(document_id, model, voice, first_block);

-- The AI assistant's book jobs (src/reader/assistant_jobs.py). Deleting the source document deletes its jobs and
-- their pieces; the result is a document of its own and stays.
CREATE TABLE IF NOT EXISTS assistant_jobs (
  id TEXT PRIMARY KEY,
  owner_id INTEGER,
  document_id TEXT NOT NULL REFERENCES reader_documents(id) ON DELETE CASCADE,
  preset_id TEXT NOT NULL,
  settings_json TEXT NOT NULL,
  first_chapter INTEGER,
  last_chapter INTEGER,
  title TEXT NOT NULL,
  status TEXT NOT NULL CHECK(status IN ('queued','running','done','failed','cancelled')),
  error TEXT,
  error_message TEXT,
  result_document_id TEXT REFERENCES reader_documents(id) ON DELETE SET NULL,
  created TEXT NOT NULL,
  updated TEXT NOT NULL,
  -- A part of the document by block index (migration 8): set instead of the chapters, or neither for all of it.
  first_block INTEGER,
  last_block INTEGER
);
CREATE INDEX IF NOT EXISTS idx_assistant_jobs_document ON assistant_jobs(document_id);
CREATE INDEX IF NOT EXISTS idx_assistant_jobs_result ON assistant_jobs(result_document_id);

-- One saved answer per piece, keyed by a hash of the settings that reach the AI and the piece's text and blocks.
CREATE TABLE IF NOT EXISTS assistant_pieces (
  key TEXT PRIMARY KEY,
  job_id TEXT NOT NULL REFERENCES assistant_jobs(id) ON DELETE CASCADE,
  chapter_index INTEGER NOT NULL,
  first_block INTEGER NOT NULL,
  last_block INTEGER NOT NULL,
  text TEXT NOT NULL,
  thinking TEXT,
  finish_reason TEXT,
  created TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_assistant_pieces_job ON assistant_pieces(job_id);

CREATE TABLE IF NOT EXISTS compositions (
  id TEXT PRIMARY KEY,
  owner_id INTEGER,
  name TEXT,
  sample_rate INTEGER NOT NULL DEFAULT 24000,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  render_output_path TEXT,
  tracks_json TEXT,
  meta_json TEXT
);
"""
