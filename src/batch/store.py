"""SQLite-backed batch job store for async transcription jobs.

Each job is its submitter's (src/auth/ownership.py): get, list, count and delete see only the current owner's jobs.
``update`` is the worker's, by a job id it was handed. Jobs from before accounts (``owner_id`` LEGACY_OWNER) go to the
first admin at startup (claim_legacy).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from src.auth.ownership import LEGACY_OWNER, owner_id


@dataclass
class BatchJob:
    """Represents a batch transcription job."""

    job_id: str
    status: Literal["queued", "running", "done", "failed"] = "queued"
    created_at: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    model: str = ""
    files: list[str] = field(default_factory=list)
    options: dict[str, Any] = field(default_factory=dict)
    results: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    def to_summary(self) -> dict[str, Any]:
        """Return job metadata without results blob."""
        return {
            "job_id": self.job_id,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "model": self.model,
            "file_count": len(self.files),
            "error": self.error,
        }

    def to_detail(self) -> dict[str, Any]:
        """Return full job detail including results."""
        d = self.to_summary()
        d["files"] = self.files
        d["options"] = self.options
        d["results"] = self.results
        return d


_SCHEMA = """
CREATE TABLE IF NOT EXISTS batch_jobs (
    job_id TEXT PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'queued',
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    payload TEXT NOT NULL,
    owner_id INTEGER
);
"""


class BatchJobStore:
    """SQLite-backed store for batch transcription jobs."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is None:
            from src.config import settings
            data_dir = Path(settings.os_studio_db_path).parent
            try:
                data_dir.mkdir(parents=True, exist_ok=True)
            except PermissionError:
                import tempfile
                data_dir = Path(tempfile.gettempdir())
            db_path = data_dir / "batch_jobs.db"
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        # Queued jobs' uploads wait here rather than in RAM until the worker reads them.
        self.audio_root = self._db_path.parent / "batch_audio"
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._init_db()

    def audio_dir(self, job_id: str) -> Path:
        """Directory holding a job's spooled uploads until the job finishes."""
        if job_id in ("", ".", "..") or Path(job_id).name != job_id:
            raise ValueError(f"Invalid batch job id: {job_id!r}")
        return self.audio_root / job_id

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
        return self._conn

    @contextmanager
    def _writing(self) -> Iterator[sqlite3.Connection]:
        """Hold the connection for one write: commit it, or roll it back on any error.

        A failed write must not stay open, keeping SQLite's write lock until a later commit.
        """
        with self._lock:
            conn = self._get_conn()
            try:
                yield conn
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    def _init_db(self) -> None:
        with self._writing() as conn:
            conn.executescript(_SCHEMA)
            if "owner_id" not in {row[1] for row in conn.execute("PRAGMA table_info(batch_jobs)")}:
                # A batch_jobs.db from before accounts: its jobs are marked until claim_legacy gives them an owner.
                conn.execute("ALTER TABLE batch_jobs ADD COLUMN owner_id INTEGER")
                conn.execute("UPDATE batch_jobs SET owner_id = ?", (LEGACY_OWNER,))
            conn.execute("CREATE INDEX IF NOT EXISTS idx_batch_jobs_owner ON batch_jobs(owner_id, created_at DESC)")

    def claim_legacy(self, owner: int) -> int:
        """The jobs from before accounts become ``owner``'s. Returns how many."""
        with self._writing() as conn:
            return conn.execute("UPDATE batch_jobs SET owner_id = ? WHERE owner_id = ?", (owner, LEGACY_OWNER)).rowcount

    def remove_owner(self, owner: int) -> list[str]:
        """Delete every job of ``owner`` (its account was deleted). Returns their ids."""
        with self._writing() as conn:
            ids = [row[0] for row in conn.execute("SELECT job_id FROM batch_jobs WHERE owner_id = ?", (owner,))]
            conn.execute("DELETE FROM batch_jobs WHERE owner_id = ?", (owner,))
        return ids

    def _job_from_row(self, row: sqlite3.Row) -> BatchJob:
        # A job stored by an earlier version can hold NaN or Infinity (a temperature); JSON responses can't carry them.
        payload = json.loads(row["payload"], parse_constant=lambda _constant: None)
        return BatchJob(
            job_id=row["job_id"],
            status=row["status"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            model=payload.get("model", ""),
            files=payload.get("files", []),
            options=payload.get("options", {}),
            results=payload.get("results", []),
            error=payload.get("error"),
        )

    def _payload(self, job: BatchJob) -> str:
        return json.dumps({
            "model": job.model,
            "files": job.files,
            "options": job.options,
            "results": job.results,
            "error": job.error,
        })

    def create(self, job: BatchJob) -> BatchJob:
        """Insert a new job of the current owner into the store."""
        with self._writing() as conn:
            conn.execute(
                "INSERT INTO batch_jobs (job_id, status, created_at, started_at, finished_at, payload, owner_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (job.job_id, job.status, job.created_at, job.started_at, job.finished_at, self._payload(job),
                 owner_id()),
            )
        return job

    def get(self, job_id: str) -> BatchJob | None:
        """One of the owner's jobs by ID, or None."""
        with self._lock:
            conn = self._get_conn()
            row = conn.execute("SELECT * FROM batch_jobs WHERE job_id = ? AND owner_id = ?",
                               (job_id, owner_id())).fetchone()
        if row is None:
            return None
        return self._job_from_row(row)

    def update(self, job_id: str, **fields: Any) -> bool:
        """Update specific fields of a job (the worker's, by the id it was handed). Returns True if updated."""
        with self._writing() as conn:
            row = conn.execute("SELECT * FROM batch_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return False

            job = self._job_from_row(row)

            # Direct DB column fields
            col_updates: list[str] = []
            col_params: list[Any] = []
            for col in ("status", "started_at", "finished_at"):
                if col in fields:
                    setattr(job, col, fields.pop(col))
                    col_updates.append(f"{col} = ?")
                    col_params.append(getattr(job, col))

            # Everything else goes into the payload
            for k, v in fields.items():
                if hasattr(job, k):
                    setattr(job, k, v)

            payload = self._payload(job)
            col_updates.append("payload = ?")
            col_params.append(payload)

            col_params.append(job_id)
            conn.execute(
                f"UPDATE batch_jobs SET {', '.join(col_updates)} WHERE job_id = ?",
                tuple(col_params),
            )
        return True

    def list_jobs(self, limit: int = 50, status: str | None = None, *, everyone: bool = False) -> list[BatchJob]:
        """List the owner's jobs (every account's with ``everyone``: startup's recovery), optionally filtered by
        status."""
        conditions, params = [], []
        if not everyone:
            conditions.append("owner_id = ?")
            params.append(owner_id())
        if status:
            conditions.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(conditions)} " if conditions else ""
        with self._lock:
            rows = self._get_conn().execute(
                f"SELECT * FROM batch_jobs {where}ORDER BY created_at DESC LIMIT ?", (*params, limit)
            ).fetchall()
        return [self._job_from_row(r) for r in rows]

    def count(self, status: str | None = None) -> int:
        """Count the owner's jobs, optionally filtered by status, ignoring any list limit."""
        with self._lock:
            conn = self._get_conn()
            if status:
                row = conn.execute("SELECT COUNT(*) FROM batch_jobs WHERE status = ? AND owner_id = ?",
                                   (status, owner_id())).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) FROM batch_jobs WHERE owner_id = ?", (owner_id(),)).fetchone()
        return row[0]

    def delete(self, job_id: str) -> bool:
        """Delete one of the owner's jobs by ID. Returns True if deleted."""
        with self._writing() as conn:
            cursor = conn.execute("DELETE FROM batch_jobs WHERE job_id = ? AND owner_id = ?", (job_id, owner_id()))
        return cursor.rowcount > 0
