"""Short-lived signed links for rendered Reader audio.

An HTML audio element cannot send an ``Authorization`` header, so part audio is
served from links carrying an expiry and an HMAC signature instead of the API key.
The signature covers the account the part belongs to (``u``), so a link only ever
serves that account's audio.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

MEDIA_PREFIX = "/v1/reader/media/"
KEY_BYTES = 32


class MediaSigner:
    def __init__(self, secret_file: str | os.PathLike | None = None) -> None:
        """Links are signed with a random key: kept in ``secret_file`` (made on first use), so links stay valid
        across a restart until they expire, or for this process alone without one or when it can't be written.
        It never comes from the API key, so a link says nothing about it."""
        self._secret_file = Path(secret_file) if secret_file else None
        self._key: bytes | None = None
        self._lock = threading.Lock()

    def _signing_key(self) -> bytes:
        with self._lock:
            if self._key is None:
                self._key = self._load_or_create()
            return self._key

    def _load_or_create(self) -> bytes:
        path = self._secret_file
        if path is None:
            return secrets.token_bytes(KEY_BYTES)
        try:
            key = path.read_bytes()
            if len(key) == KEY_BYTES:
                return key
            logger.warning("Reader audio-link key %s is damaged; making a new one", path)
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("Can't read the Reader audio-link key %s (%s); links last until a restart", path, exc)
            return secrets.token_bytes(KEY_BYTES)
        key = secrets.token_bytes(KEY_BYTES)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(key)
            os.replace(temporary, path)
        except OSError as exc:
            logger.warning("Can't save the Reader audio-link key %s (%s); links last until a restart", path, exc)
        return key

    def _signature(self, part_id: str, owner: int, expires: int) -> str:
        message = f"{part_id}:{owner}:{expires}".encode("utf-8")
        return hmac.new(self._signing_key(), message, hashlib.sha256).hexdigest()[:32]

    def url(self, part_id: str, ttl_s: int, owner: int) -> str:
        expires = int(time.time()) + max(60, ttl_s)
        return f"{MEDIA_PREFIX}{part_id}.mp3?exp={expires}&u={owner}&sig={self._signature(part_id, owner, expires)}"

    def verify(self, part_id: str, owner: int, expires: int, signature: str) -> bool:
        if expires < time.time():
            return False
        return hmac.compare_digest(self._signature(part_id, owner, expires), signature)
