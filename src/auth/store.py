"""auth.db: accounts, sessions, API tokens and the sign-in log, in a SQLite file of its own (mode 0600).

Nothing reversible is stored: passwords as Argon2id hashes, sessions, tokens, known devices and recovery codes as the
SHA-256 of a random value. The one secret the server must read back, an authenticator app's, is encrypted (src/auth/twostep.py).
"""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin', 'member')),
    disabled INTEGER NOT NULL DEFAULT 0,
    must_change_password INTEGER NOT NULL DEFAULT 0,
    default_password INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    password_changed_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id_hash TEXT PRIMARY KEY,
    public_id TEXT NOT NULL UNIQUE,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    last_seen_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    authenticated_at REAL NOT NULL,
    user_agent TEXT NOT NULL DEFAULT '',
    ip TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS sessions_user ON sessions (user_id);
CREATE TABLE IF NOT EXISTS api_tokens (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    prefix TEXT NOT NULL,
    created_at REAL NOT NULL,
    last_used_at REAL,
    expires_at REAL
);
-- The ids of deleted accounts: a new account never gets one, so nothing saved under it can become another's.
CREATE TABLE IF NOT EXISTS retired_user_ids (
    id INTEGER PRIMARY KEY
);
-- Two-step sign-in. The authenticator app's secret is encrypted with the key in auth.key (src/auth/twostep.py);
-- last_step is the last 30-second step whose code was accepted, so each code works once.
CREATE TABLE IF NOT EXISTS totp (
    user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    secret BLOB NOT NULL,
    confirmed INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    last_step INTEGER NOT NULL DEFAULT -1
);
CREATE TABLE IF NOT EXISTS recovery_codes (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    code_hash TEXT NOT NULL,
    UNIQUE (user_id, code_hash)
);
CREATE TABLE IF NOT EXISTS passkeys (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    credential_id TEXT NOT NULL UNIQUE,
    public_key BLOB NOT NULL,
    sign_count INTEGER NOT NULL DEFAULT 0,
    rp_id TEXT NOT NULL,
    name TEXT NOT NULL,
    transports TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    last_used_at REAL
);
CREATE INDEX IF NOT EXISTS passkeys_user ON passkeys (user_id);
-- Browsers that signed in to an account before (the __Host-os_device cookie, kept as its SHA-256): their sign-ins
-- skip the account's ceiling on failed sign-ins from any address (src/auth/core.py).
CREATE TABLE IF NOT EXISTS known_devices (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    id_hash TEXT NOT NULL,
    created_at REAL NOT NULL,
    last_used_at REAL NOT NULL,
    user_agent TEXT NOT NULL DEFAULT '',
    UNIQUE (user_id, id_hash)
);
-- What an account's next sign-in tells it, once.
CREATE TABLE IF NOT EXISTS account_notices (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    at REAL NOT NULL,
    PRIMARY KEY (user_id, kind)
);
CREATE TABLE IF NOT EXISTS auth_events (
    id INTEGER PRIMARY KEY,
    at REAL NOT NULL,
    user_id INTEGER,
    username_tried TEXT NOT NULL DEFAULT '',
    event TEXT NOT NULL,
    ip TEXT NOT NULL DEFAULT ''
);
"""

# The sign-in log keeps this many events, newest first.
MAX_EVENTS = 10_000

def printable(text: str) -> str:
    """``text`` with control characters (CR and LF among them) written as escapes, so a logged or shown name stays
    one line."""
    return "".join(ch if ch.isprintable() else ch.encode("unicode_escape").decode("ascii") for ch in str(text))


USER_FIELDS = ("password_hash", "role", "disabled", "must_change_password", "default_password", "password_changed_at")


def _private_file(path: Path) -> None:
    """Create ``path`` readable and writable by this user only, or narrow an existing file to that."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    os.close(fd)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass  # a file system without POSIX modes


class AuthStore:
    """One connection, shared by every thread under a lock: each statement is a short primary-key read or write."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.prepared = False  # src.auth.core.store_for: the first admin is in place
        _private_file(self.path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _run(self, sql: str, params: tuple | dict = ()) -> sqlite3.Cursor:
        with self._lock:
            cursor = self._conn.execute(sql, params)
            self._conn.commit()
            return cursor

    def _all(self, sql: str, params: tuple | dict = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(row) for row in self._conn.execute(sql, params).fetchall()]

    def _one(self, sql: str, params: tuple | dict = ()) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
            return dict(row) if row is not None else None

    # ── Users ────────────────────────────────────────────────────────────────

    def user_count(self) -> int:
        return self._one("SELECT COUNT(*) AS n FROM users")["n"]

    def get_user(self, user_id: int) -> dict[str, Any] | None:
        return self._one("SELECT * FROM users WHERE id = ?", (user_id,))

    def find_user(self, username: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM users WHERE username = ?", (username,))

    def list_users(self) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM users ORDER BY username COLLATE NOCASE")

    def create_user(self, username: str, password_hash: str, role: str, *, now: float,
                    must_change_password: bool = False, default_password: bool = False) -> dict[str, Any]:
        with self._lock:
            # Past every id there has been: a deleted account's id is never given again.
            next_id = self._one(
                "SELECT MAX(COALESCE((SELECT MAX(id) FROM users), 0), COALESCE((SELECT MAX(id) FROM retired_user_ids), "
                "0)) + 1 AS id"
            )["id"]
            try:
                cursor = self._run(
                    "INSERT INTO users (id, username, password_hash, role, must_change_password, default_password, "
                    "created_at, password_changed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (next_id, username, password_hash, role, int(must_change_password), int(default_password), now,
                     now),
                )
            except sqlite3.IntegrityError:  # the user name is taken
                self._conn.rollback()
                raise
        return self.get_user(cursor.lastrowid)

    def update_user(self, user_id: int, **fields: Any) -> None:
        unknown = set(fields) - set(USER_FIELDS)
        if unknown:
            raise ValueError(f"not user fields: {sorted(unknown)}")
        if fields:
            assignments = ", ".join(f"{name} = :{name}" for name in fields)
            self._run(f"UPDATE users SET {assignments} WHERE id = :id", {**fields, "id": user_id})

    def delete_user(self, user_id: int) -> None:
        with self._lock:
            self._conn.execute("INSERT OR IGNORE INTO retired_user_ids (id) VALUES (?)", (user_id,))
            self._run("DELETE FROM users WHERE id = ?", (user_id,))

    def retired_ids(self) -> list[int]:
        """The ids of deleted accounts."""
        return [row["id"] for row in self._all("SELECT id FROM retired_user_ids ORDER BY id")]

    def first_admin(self) -> dict[str, Any] | None:
        """The oldest admin account, an enabled one first: what was saved before accounts becomes its."""
        return self._one("SELECT * FROM users WHERE role = 'admin' ORDER BY disabled, id LIMIT 1")

    def enabled_admins(self) -> list[int]:
        return [row["id"] for row in self._all("SELECT id FROM users WHERE role = 'admin' AND disabled = 0")]

    def change_keeping_an_admin(self, user_id: int, fields: dict[str, Any] | None = None) -> bool:
        """Update a user with ``fields``, or delete it when ``fields`` is None, unless that leaves no enabled admin;
        False then. The check and the change hold the store's lock, so two changes can't each leave the other admin
        the last."""
        with self._lock:
            user = self.get_user(user_id)
            if user is None:
                return True
            after = None if fields is None else {**user, **fields}
            stays = after is not None and after["role"] == "admin" and not after["disabled"]
            others = [uid for uid in self.enabled_admins() if uid != user_id]
            if not stays and not others and user["role"] == "admin" and not user["disabled"]:
                return False
            if fields is None:
                self.delete_user(user_id)
            else:
                self.update_user(user_id, **fields)
            return True

    # ── Sessions ─────────────────────────────────────────────────────────────

    def create_session(self, *, id_hash: str, public_id: str, user_id: int, now: float, expires_at: float,
                       user_agent: str, ip: str) -> None:
        self._run(
            "INSERT INTO sessions (id_hash, public_id, user_id, created_at, last_seen_at, expires_at, "
            "authenticated_at, user_agent, ip) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (id_hash, public_id, user_id, now, now, expires_at, now, user_agent, ip),
        )

    def get_session(self, id_hash: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM sessions WHERE id_hash = ?", (id_hash,))

    def touch_session(self, id_hash: str, now: float) -> None:
        self._run("UPDATE sessions SET last_seen_at = ? WHERE id_hash = ?", (now, id_hash))

    def set_authenticated(self, id_hash: str, now: float) -> None:
        self._run("UPDATE sessions SET authenticated_at = ? WHERE id_hash = ?", (now, id_hash))

    def delete_session(self, id_hash: str) -> None:
        self._run("DELETE FROM sessions WHERE id_hash = ?", (id_hash,))

    def delete_user_session(self, user_id: int, public_id: str) -> bool:
        return self._run("DELETE FROM sessions WHERE user_id = ? AND public_id = ?", (user_id, public_id)).rowcount > 0

    def delete_sessions_for(self, user_id: int, *, keep: str | None = None) -> int:
        return self._run("DELETE FROM sessions WHERE user_id = ? AND id_hash IS NOT ?", (user_id, keep)).rowcount

    def list_sessions(self, user_id: int) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM sessions WHERE user_id = ? ORDER BY last_seen_at DESC", (user_id,))

    def prune_sessions(self, now: float, idle_s: float) -> int:
        return self._run(
            "DELETE FROM sessions WHERE expires_at <= ? OR last_seen_at <= ?", (now, now - idle_s)
        ).rowcount

    # ── API tokens ───────────────────────────────────────────────────────────

    def create_token(self, *, user_id: int, name: str, token_hash: str, prefix: str, now: float,
                     expires_at: float | None, cap: int | None = None) -> dict[str, Any] | None:
        """The new token, or None when the user already holds ``cap``. The count and the insert hold the store's lock,
        so parallel requests can't pass the cap together."""
        with self._lock:
            if cap is not None and self.count_tokens(user_id) >= cap:
                return None
            cursor = self._run(
                "INSERT INTO api_tokens (user_id, name, token_hash, prefix, created_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, name, token_hash, prefix, now, expires_at),
            )
            return self.get_token(cursor.lastrowid)

    def count_tokens(self, user_id: int) -> int:
        return self._one("SELECT COUNT(*) AS n FROM api_tokens WHERE user_id = ?", (user_id,))["n"]

    def delete_tokens_for(self, user_id: int) -> int:
        return self._run("DELETE FROM api_tokens WHERE user_id = ?", (user_id,)).rowcount

    def get_token(self, token_id: int) -> dict[str, Any] | None:
        return self._one(
            "SELECT t.*, u.username FROM api_tokens t JOIN users u ON u.id = t.user_id WHERE t.id = ?", (token_id,))

    def find_token(self, token_hash: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM api_tokens WHERE token_hash = ?", (token_hash,))

    def list_tokens(self, user_id: int) -> list[dict[str, Any]]:
        return self._all(
            "SELECT t.*, u.username FROM api_tokens t JOIN users u ON u.id = t.user_id WHERE t.user_id = ? "
            "ORDER BY t.created_at DESC", (user_id,))

    def touch_token(self, token_id: int, now: float) -> None:
        self._run("UPDATE api_tokens SET last_used_at = ? WHERE id = ?", (now, token_id))

    def delete_token(self, token_id: int) -> bool:
        return self._run("DELETE FROM api_tokens WHERE id = ?", (token_id,)).rowcount > 0

    # ── Two-step sign-in ─────────────────────────────────────────────────────

    def two_step_users(self) -> set[int]:
        """The accounts with two-step sign-in on: a confirmed authenticator app or a passkey."""
        return {row["user_id"] for row in self._all(
            "SELECT user_id FROM totp WHERE confirmed = 1 UNION SELECT user_id FROM passkeys")}

    def has_two_step(self, user_id: int) -> bool:
        return self._one(
            "SELECT EXISTS (SELECT 1 FROM totp WHERE user_id = ? AND confirmed = 1) "
            "OR EXISTS (SELECT 1 FROM passkeys WHERE user_id = ?) AS on_", (user_id, user_id))["on_"] == 1

    def get_totp(self, user_id: int) -> dict[str, Any] | None:
        return self._one("SELECT * FROM totp WHERE user_id = ?", (user_id,))

    def start_totp(self, user_id: int, secret: bytes, now: float) -> bool:
        """Keep a new, unconfirmed secret; False when the account already has a confirmed one."""
        with self._lock:
            row = self.get_totp(user_id)
            if row is not None and row["confirmed"]:
                return False
            self._run("INSERT OR REPLACE INTO totp (user_id, secret, confirmed, created_at, last_step) "
                      "VALUES (?, ?, 0, ?, -1)", (user_id, secret, now))
            return True

    def accept_totp_step(self, user_id: int, step: int) -> bool:
        """Take the code of ``step``: False when it, or a later one, was already taken."""
        return self._run("UPDATE totp SET last_step = ? WHERE user_id = ? AND last_step < ?",
                         (step, user_id, step)).rowcount == 1

    def confirm_totp(self, user_id: int) -> None:
        self._run("UPDATE totp SET confirmed = 1 WHERE user_id = ?", (user_id,))

    def replace_recovery_codes(self, user_id: int, code_hashes: list[str]) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM recovery_codes WHERE user_id = ?", (user_id,))
            self._conn.executemany("INSERT INTO recovery_codes (user_id, code_hash) VALUES (?, ?)",
                                   [(user_id, code_hash) for code_hash in code_hashes])
            self._conn.commit()

    def use_recovery_code(self, user_id: int, code_hash: str) -> bool:
        """Take a recovery code: it works once."""
        return self._run("DELETE FROM recovery_codes WHERE user_id = ? AND code_hash = ?",
                         (user_id, code_hash)).rowcount == 1

    def count_recovery_codes(self, user_id: int) -> int:
        return self._one("SELECT COUNT(*) AS n FROM recovery_codes WHERE user_id = ?", (user_id,))["n"]

    def add_passkey(self, *, user_id: int, credential_id: str, public_key: bytes, sign_count: int, rp_id: str,
                    name: str, transports: str, now: float, cap: int) -> dict[str, Any] | None:
        """The new passkey, or None when the account already has ``cap``, or that credential."""
        with self._lock:
            if self.count_passkeys(user_id) >= cap or self.find_passkey(credential_id) is not None:
                return None
            cursor = self._run(
                "INSERT INTO passkeys (user_id, credential_id, public_key, sign_count, rp_id, name, transports, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (user_id, credential_id, public_key, sign_count, rp_id, name, transports, now))
            return self._one("SELECT * FROM passkeys WHERE id = ?", (cursor.lastrowid,))

    def count_passkeys(self, user_id: int) -> int:
        return self._one("SELECT COUNT(*) AS n FROM passkeys WHERE user_id = ?", (user_id,))["n"]

    def list_passkeys(self, user_id: int) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM passkeys WHERE user_id = ? ORDER BY created_at", (user_id,))

    def find_passkey(self, credential_id: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM passkeys WHERE credential_id = ?", (credential_id,))

    def get_passkey(self, user_id: int, passkey_id: int) -> dict[str, Any] | None:
        return self._one("SELECT * FROM passkeys WHERE id = ? AND user_id = ?", (passkey_id, user_id))

    def rename_passkey(self, user_id: int, passkey_id: int, name: str) -> bool:
        return self._run("UPDATE passkeys SET name = ? WHERE id = ? AND user_id = ?",
                         (name, passkey_id, user_id)).rowcount == 1

    def use_passkey(self, passkey_id: int, sign_count: int, now: float) -> None:
        self._run("UPDATE passkeys SET sign_count = ?, last_used_at = ? WHERE id = ?", (sign_count, now, passkey_id))

    def delete_passkey_keeping_a_method(self, user_id: int, passkey_id: int) -> bool | None:
        """Delete a passkey: None when there is no such one of the account's, False when it is the account's only
        second step (turning two-step sign-in off is the way to remove that)."""
        with self._lock:
            if self.get_passkey(user_id, passkey_id) is None:
                return None
            totp = self.get_totp(user_id)
            if self.count_passkeys(user_id) == 1 and not (totp and totp["confirmed"]):
                return False
            self._run("DELETE FROM passkeys WHERE id = ? AND user_id = ?", (passkey_id, user_id))
            return True

    def clear_two_step(self, user_id: int) -> None:
        """Turn two-step sign-in off: the authenticator app, the passkeys and the recovery codes go."""
        with self._lock:
            for table in ("totp", "passkeys", "recovery_codes"):
                self._conn.execute(f"DELETE FROM {table} WHERE user_id = ?", (user_id,))
            self._conn.commit()

    # ── Known devices ────────────────────────────────────────────────────────

    def find_device(self, user_id: int, id_hash: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM known_devices WHERE user_id = ? AND id_hash = ?", (user_id, id_hash))

    def remember_device(self, *, user_id: int, id_hash: str, replaces: str | None, now: float, user_agent: str,
                        cap: int) -> None:
        """Mark a device known to the account by its new token's hash, in place of the token ``replaces`` when the
        account knows that one (it keeps its first sign-in); past ``cap`` the account's least recently used one
        goes."""
        with self._lock:
            replaced = replaces is not None and self._conn.execute(
                "UPDATE known_devices SET id_hash = ?, last_used_at = ?, user_agent = ? WHERE user_id = ? AND "
                "id_hash = ?", (id_hash, now, user_agent, user_id, replaces)).rowcount == 1
            if not replaced:
                self._conn.execute(
                    "INSERT INTO known_devices (user_id, id_hash, created_at, last_used_at, user_agent) "
                    "VALUES (?, ?, ?, ?, ?)", (user_id, id_hash, now, now, user_agent))
            self._conn.execute(
                "DELETE FROM known_devices WHERE user_id = ? AND id NOT IN (SELECT id FROM known_devices WHERE "
                "user_id = ? ORDER BY last_used_at DESC, id DESC LIMIT ?)", (user_id, user_id, cap))
            self._conn.commit()

    def list_devices(self, user_id: int) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM known_devices WHERE user_id = ? ORDER BY last_used_at DESC", (user_id,))

    def delete_device(self, user_id: int, device_id: int) -> bool:
        return self._run("DELETE FROM known_devices WHERE user_id = ? AND id = ?", (user_id, device_id)).rowcount > 0

    def delete_devices_for(self, user_id: int, *, keep: str | None = None) -> int:
        """Forget the account's known devices, but the one whose hash is ``keep``."""
        return self._run("DELETE FROM known_devices WHERE user_id = ? AND id_hash IS NOT ?", (user_id, keep)).rowcount

    def prune_devices(self, before: float) -> int:
        return self._run("DELETE FROM known_devices WHERE last_used_at <= ?", (before,)).rowcount

    # ── Notices ──────────────────────────────────────────────────────────────

    def add_notice(self, user_id: int, kind: str, now: float) -> None:
        self._run("INSERT OR REPLACE INTO account_notices (user_id, kind, at) VALUES (?, ?, ?)", (user_id, kind, now))

    def take_notices(self, user_id: int) -> list[str]:
        """The account's notices, oldest first; each is given once."""
        with self._lock:
            kinds = [row["kind"] for row in self._all(
                "SELECT kind FROM account_notices WHERE user_id = ? ORDER BY at", (user_id,))]
            self._run("DELETE FROM account_notices WHERE user_id = ?", (user_id,))
            return kinds

    # ── The sign-in log ──────────────────────────────────────────────────────

    def record_event(self, event: str, *, now: float, user_id: int | None = None, username_tried: str = "",
                     ip: str = "") -> None:
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO auth_events (at, user_id, username_tried, event, ip) VALUES (?, ?, ?, ?, ?)",
                (now, user_id, printable(username_tried[:200]), event, printable(ip)),
            )
            if cursor.lastrowid % 100 == 0:
                self._conn.execute("DELETE FROM auth_events WHERE id <= ?", (cursor.lastrowid - MAX_EVENTS,))
            self._conn.commit()

    def events(self, limit: int = 100) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM auth_events ORDER BY id DESC LIMIT ?", (limit,))


_stores: dict[Path, AuthStore] = {}
_stores_lock = threading.Lock()


def get_store(path: Path) -> AuthStore:
    """The open store for ``path``, opened on first use."""
    path = Path(path)
    with _stores_lock:
        store = _stores.get(path)
        if store is None:
            store = _stores[path] = AuthStore(path)
        return store


def close_all() -> None:
    with _stores_lock:
        for store in _stores.values():
            store.close()
        _stores.clear()
