"""Password hashing (Argon2id) and the rules a new password must meet."""

from __future__ import annotations

import functools
import threading

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

MIN_LENGTH = 12
MAX_LENGTH = 128
# The first admin's password until it is changed; it never passes check_new_password.
DEFAULT_ADMIN_PASSWORD = "admin"

# Each hash takes 64 MiB for a moment: at most this many run at once.
_HASH_SLOTS = threading.BoundedSemaphore(2)
_hasher = PasswordHasher()  # argon2-cffi's defaults: Argon2id, 64 MiB, 3 passes, 4 lanes

# The most common passwords of 12 characters or more; shorter ones fail the length rule.
COMMON_PASSWORDS = frozenset({
    "123456789012", "1234567890123", "12345678901234", "123456789123", "1234567891011",
    "000000000000", "111111111111", "123123123123", "123412341234", "112233445566",
    "password1234", "password12345", "password123456", "passwordpassword", "password!123",
    "qwertyuiop12", "qwertyuiopasdf", "qwertyuiopasdfgh", "qwerty123456", "1qaz2wsx3edc",
    "1q2w3e4r5t6y", "q1w2e3r4t5y6", "asdfghjkl123", "zxcvbnm12345", "abcdefghijkl",
    "abc123456789", "iloveyou1234", "letmein12345", "welcome12345", "welcome123456",
    "administrator", "administrator1", "admin1234567", "adminadminadmin", "changeme1234",
    "trustno1trustno1", "sunshine1234", "football1234", "baseball1234", "monkey123456",
    "princess1234", "dragon123456", "superman1234", "starwars1234", "master123456",
    "opensesame12", "openspeech12", "open-speech1", "openspeech123", "correcthorsebatterystaple",
})


def hash_password(password: str) -> str:
    with _HASH_SLOTS:
        return _hasher.hash(password)


@functools.lru_cache(maxsize=1)
def dummy_hash() -> str:
    """A hash no password is known for: an unknown user is checked against it, so the answer takes as long."""
    import secrets

    return hash_password(secrets.token_urlsafe(32))


def verify_password(stored_hash: str | None, password: str) -> tuple[bool, bool]:
    """(matches, needs_rehash). Always runs one hash: against ``dummy_hash()`` when there is no stored hash."""
    target = stored_hash or dummy_hash()
    with _HASH_SLOTS:
        try:
            _hasher.verify(target, password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            return False, False
    if stored_hash is None:
        return False, False
    return True, _hasher.check_needs_rehash(stored_hash)


def check_new_password(password: object, username: str = "") -> str | None:
    """Why ``password`` can't be used, or None. NIST SP 800-63B: 12 to 128 characters of any kind, not a common
    password, not the user name."""
    if not isinstance(password, str):
        return "password must be text"
    if len(password) < MIN_LENGTH:
        return f"The password needs at least {MIN_LENGTH} characters."
    if len(password) > MAX_LENGTH:
        return f"The password can have at most {MAX_LENGTH} characters."
    folded = password.casefold()
    if folded in COMMON_PASSWORDS or len(set(folded)) == 1:
        return "That password is too common. Choose another."
    if username and folded == username.casefold():
        return "The password can't be the user name."
    return None
