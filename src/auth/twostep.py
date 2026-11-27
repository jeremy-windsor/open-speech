"""Two-step sign-in: authenticator-app codes (TOTP), recovery codes and passkeys (WebAuthn), and the pending sign-in
between the password and the second step.

- TOTP is RFC 6238 with SHA-1, 6 digits and 30-second steps, one step either side accepted. Each code works once: the
  last accepted step is kept per account and only a later one is taken.
- The authenticator app's secret is encrypted with AES-256-GCM under a random server key in a file of its own
  (OS_AUTH_KEY_PATH, by default auth.key beside auth.db; mode 0600, made once on first use), bound to its account. A
  copy of auth.db alone doesn't reveal it; whoever can read both files as the server's user can. On POSIX a key file
  other users can read or write, or that another user owns, is refused.
- Wrong codes count per address and account like wrong passwords, in counters of their own, and past
  TOTP_CEILING wrong authenticator codes within an hour, from any addresses, the account's authenticator codes are
  refused for an hour (recovery codes and passkeys still work).
- Recovery codes are 16 random characters (80 bits); only their SHA-256 is kept, and each works once.
- Passkeys: the relying party is the host name the browser asked for (X-Forwarded-Host and -Proto count only with
  OS_TRUST_PROXY), and only HTTPS on a host name (or localhost) offers them: browsers refuse them on an IP address or
  a page with a certificate warning. A challenge works once, for a few minutes, for the sign-in or session it was
  made for; the browser's origin and the relying party must match exactly.
- A pending sign-in (the password was right, the second step is due) lives in memory for 5 minutes behind an HttpOnly
  cookie of its own, works once, and ends after a few wrong codes. Nothing but the second-step routes reads it.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import quote

from src.auth.core import LoginThrottle
from src.auth.limits import FailureCounter, SignInLimits
from src.auth.store import AuthStore

logger = logging.getLogger(__name__)

ISSUER = "Open Speech"

# ── TOTP (RFC 6238) ──────────────────────────────────────────────────────────

TOTP_DIGITS = 6
TOTP_PERIOD = 30
TOTP_WINDOW = 1
SECRET_BYTES = 20


def hotp(key: bytes, counter: int, digits: int = TOTP_DIGITS, digest: str = "sha1") -> str:
    """RFC 4226: the code for ``counter``."""
    mac = hmac.new(key, counter.to_bytes(8, "big"), digest).digest()
    offset = mac[-1] & 0x0F
    value = int.from_bytes(mac[offset:offset + 4], "big") & 0x7FFFFFFF
    return str(value % 10 ** digits).zfill(digits)


def totp(key: bytes, at: float, digits: int = TOTP_DIGITS, digest: str = "sha1") -> str:
    """RFC 6238: the code at Unix time ``at``."""
    return hotp(key, int(at // TOTP_PERIOD), digits, digest)


# Wrong second steps: a delay per address and account, OS_AUTH_FAILURE_LIMIT per address and account with the
# coarse cap per address, one check at a time per account; and the account's own ceiling on authenticator codes.
code_delay = LoginThrottle()
code_limits = SignInLimits()
TOTP_CEILING = 10
TOTP_LOCK_S = 3600
totp_ceiling = FailureCounter(TOTP_CEILING, window_s=3600.0, lockout_s=TOTP_LOCK_S)


def code_digits(code: object) -> str:
    """A typed code with its spaces and dashes taken out."""
    return "".join(ch for ch in str(code or "") if ch not in " -\t")


def matching_step(key: bytes, code: object, at: float) -> int | None:
    """The 30-second step, within one either side of ``at``, whose code ``code`` is; None for none."""
    typed = code_digits(code)
    if len(typed) != TOTP_DIGITS or not typed.isascii() or not typed.isdigit():
        return None
    now = int(at // TOTP_PERIOD)
    found = None
    for step in range(now - TOTP_WINDOW, now + TOTP_WINDOW + 1):
        if hmac.compare_digest(hotp(key, step), typed) and found is None:
            found = step
    return found


def new_secret() -> bytes:
    return secrets.token_bytes(SECRET_BYTES)


def secret_text(secret: bytes) -> str:
    return base64.b32encode(secret).decode("ascii").rstrip("=")


def otpauth_uri(secret: bytes, username: str) -> str:
    label = quote(f"{ISSUER}:{username}", safe="")
    return (f"otpauth://totp/{label}?secret={secret_text(secret)}&issuer={quote(ISSUER, safe='')}"
            f"&algorithm=SHA1&digits={TOTP_DIGITS}&period={TOTP_PERIOD}")


def qr_svg(text: str) -> str:
    """A QR code of ``text`` as an SVG document, made here (the web app loads no outside script)."""
    import io

    import segno

    out = io.BytesIO()
    segno.make(text, error="m").save(out, kind="svg", scale=6, border=2, dark="#000000", light="#ffffff",
                                     xmldecl=False, title="QR code")
    return out.getvalue().decode("utf-8")


# ── The server key for secrets at rest ───────────────────────────────────────

KEY_BYTES = 32


class KeyUnavailable(Exception):
    """The key file can't be read or saved."""


POSIX = os.name == "posix"


class SecretBox:
    """AES-256-GCM with a random key kept in ``key_file`` (made on first use, mode 0600). Never replaced: a damaged
    or unreadable file is refused rather than overwritten, so what it sealed can still be read once it is fixed; it
    is made with O_EXCL, so a second writer can't replace the first one's."""

    def __init__(self, key_file: Path) -> None:
        self.key_file = Path(key_file)
        self._key: bytes | None = None
        self._lock = threading.Lock()

    def _load(self, create: bool) -> bytes | None:
        with self._lock:
            if self._key is not None:
                return self._key
            path = self.key_file
            try:
                key = path.read_bytes()
            except FileNotFoundError:
                key = None
            except OSError as exc:
                raise KeyUnavailable(f"can't read {path}: {exc}") from exc
            if key is None:
                if not create:
                    return None
                key = self._create(path)
            if len(key) != KEY_BYTES:
                raise KeyUnavailable(f"{path} is damaged (not {KEY_BYTES} bytes)")
            self._check_private(path)
            self._key = key
            return key

    @staticmethod
    def _create(path: Path) -> bytes:
        """A new key in ``path``, or the key another writer made there first."""
        key = secrets.token_bytes(KEY_BYTES)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            try:
                return path.read_bytes()
            except OSError as exc:
                raise KeyUnavailable(f"can't read {path}: {exc}") from exc
        except OSError as exc:
            raise KeyUnavailable(f"can't save {path}: {exc}") from exc
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(key)
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            # A file left half written would be refused as damaged at every later try.
            with contextlib.suppress(OSError):
                path.unlink()
            raise KeyUnavailable(f"can't save {path}: {exc}") from exc
        return key

    @staticmethod
    def _check_private(path: Path) -> None:
        if not POSIX:
            return
        try:
            found = path.stat()
        except OSError as exc:
            raise KeyUnavailable(f"can't read {path}: {exc}") from exc
        problem = key_file_problem(found.st_mode, found.st_uid, os.geteuid())
        if problem:
            raise KeyUnavailable(f"{path} is refused: {problem}")

    def seal(self, data: bytes, context: str) -> bytes:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        key = self._load(create=True)
        nonce = secrets.token_bytes(12)
        return b"\x01" + nonce + AESGCM(key).encrypt(nonce, data, context.encode("utf-8"))

    def open(self, blob: bytes, context: str) -> bytes | None:
        """What ``seal`` sealed for ``context``, or None (another key, another context, or damaged)."""
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        try:
            key = self._load(create=False)
        except KeyUnavailable as exc:
            logger.error("Can't read the two-step sign-in key (%s): authenticator codes are refused.", exc)
            return None
        if key is None or len(blob) < 30 or blob[:1] != b"\x01":
            logger.error("An authenticator app secret can't be read with %s: its codes are refused. Use a recovery "
                         "code, or ask an admin to reset two-step sign-in.", self.key_file)
            return None
        try:
            return AESGCM(key).decrypt(blob[1:13], blob[13:], context.encode("utf-8"))
        except InvalidTag:
            logger.error("An authenticator app secret doesn't open with %s: its codes are refused. Use a recovery "
                         "code, or ask an admin to reset two-step sign-in.", self.key_file)
            return None


def key_file_problem(mode: int, owner: int, server_user: int) -> str | None:
    """Why a key file with this mode and owner is refused on POSIX, or None."""
    if mode & 0o077:
        return f"other users can read or write it (mode {mode & 0o777:o}); make it 0600"
    if owner != server_user:
        return f"it belongs to user {owner}, not to the server's user ({server_user})"
    return None


_boxes: dict[Path, SecretBox] = {}
_boxes_lock = threading.Lock()


def key_file_for(settings) -> Path:
    return Path(settings.auth_key_path)


def box_for(settings) -> SecretBox:
    path = key_file_for(settings)
    with _boxes_lock:
        box = _boxes.get(path)
        if box is None:
            box = _boxes[path] = SecretBox(path)
        return box


def totp_context(user_id: int) -> str:
    return f"open-speech totp {user_id}"


def totp_secret(settings, row: dict[str, Any] | None) -> bytes | None:
    if row is None:
        return None
    return box_for(settings).open(bytes(row["secret"]), totp_context(row["user_id"]))


# ── Recovery codes ───────────────────────────────────────────────────────────

RECOVERY_CODES = 10
RECOVERY_LENGTH = 16
# Crockford's base32 in lower case: no i, l, o or u to misread.
RECOVERY_ALPHABET = "0123456789abcdefghjkmnpqrstvwxyz"
_RECOVERY_FIXES = str.maketrans({"o": "0", "i": "1", "l": "1"})


def new_recovery_codes() -> list[str]:
    codes = []
    for _ in range(RECOVERY_CODES):
        raw = "".join(secrets.choice(RECOVERY_ALPHABET) for _ in range(RECOVERY_LENGTH))
        codes.append("-".join(raw[i:i + 4] for i in range(0, RECOVERY_LENGTH, 4)))
    return codes


def normalize_recovery_code(code: object) -> str:
    """A typed recovery code as it was made, or '' when it can't be one."""
    typed = "".join(ch for ch in str(code or "").lower() if ch not in " -\t").translate(_RECOVERY_FIXES)
    if len(typed) != RECOVERY_LENGTH or any(ch not in RECOVERY_ALPHABET for ch in typed):
        return ""
    return typed


def recovery_hash(code: object) -> str:
    normalized = normalize_recovery_code(code)
    return hashlib.sha256(f"open-speech recovery {normalized}".encode("ascii")).hexdigest() if normalized else ""


# ── Pending sign-ins ─────────────────────────────────────────────────────────

PENDING_COOKIE = "__Host-os_signin"
PENDING_TTL_S = 300
# Wrong second steps one pending sign-in takes before the password is asked again.
PENDING_TRIES = 5
# Pending sign-ins one account keeps from its known devices, and as many from other browsers; a new one pushes out
# the oldest of its own kind, never another account's.
PENDING_PER_ACCOUNT = 5


@dataclass(frozen=True)
class Pending:
    user_id: int
    username: str
    expires: float  # time.monotonic()
    failures: int = 0
    known: bool = False  # started by a known device of the account


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8", "surrogatepass")).hexdigest()


class PendingSignIns:
    """Sign-ins waiting for their second step, in memory. Each works once: ``take`` removes it, and only a wrong
    answer puts it back, until PENDING_TRIES."""

    def __init__(self, ttl_s: float = PENDING_TTL_S, max_entries: int = 10_000) -> None:
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._entries: OrderedDict[str, Pending] = OrderedDict()
        self._lock = threading.Lock()

    def create(self, user_id: int, username: str, *, known: bool = False) -> str:
        token = secrets.token_urlsafe(32)
        now = time.monotonic()
        with self._lock:
            for stale in [k for k, entry in self._entries.items() if entry.expires <= now]:
                del self._entries[stale]
            own = [k for k, entry in self._entries.items() if entry.user_id == user_id and entry.known == known]
            for oldest in own[:max(0, len(own) - PENDING_PER_ACCOUNT + 1)]:
                del self._entries[oldest]
            while len(self._entries) >= self.max_entries:
                self._entries.popitem(last=False)
            self._entries[_hash(token)] = Pending(user_id, username, now + self.ttl_s, known=known)
        return token

    def peek(self, token: str) -> Pending | None:
        if not token or len(token) > 200:
            return None
        with self._lock:
            entry = self._entries.get(_hash(token))
            if entry is not None and entry.expires <= time.monotonic():
                del self._entries[_hash(token)]
                return None
            return entry

    def take(self, token: str) -> Pending | None:
        if not token or len(token) > 200:
            return None
        with self._lock:
            entry = self._entries.pop(_hash(token), None)
        if entry is None or entry.expires <= time.monotonic():
            return None
        return entry

    def put_back(self, token: str, entry: Pending) -> None:
        """Return a pending sign-in taken for an answer that wasn't checked (none given, or a wait)."""
        if entry.expires > time.monotonic():
            with self._lock:
                self._entries[_hash(token)] = entry

    def failed(self, token: str, entry: Pending) -> bool:
        """Put a pending sign-in back after a wrong answer; False when that was its last try."""
        entry = replace(entry, failures=entry.failures + 1)
        if entry.failures >= PENDING_TRIES or entry.expires <= time.monotonic():
            return False
        with self._lock:
            self._entries[_hash(token)] = entry
        return True

    def end_for(self, user_id: int) -> None:
        with self._lock:
            for key in [k for k, entry in self._entries.items() if entry.user_id == user_id]:
                del self._entries[key]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


pending = PendingSignIns()


def pending_cookie(token: str) -> str:
    return f"{PENDING_COOKIE}={token}; Max-Age={PENDING_TTL_S}; Path=/; Secure; HttpOnly; SameSite=Strict"


def cleared_pending_cookie() -> str:
    return f"{PENDING_COOKIE}=; Max-Age=0; Path=/; Secure; HttpOnly; SameSite=Strict"


def pending_token(conn) -> str:
    return conn.cookies.get(PENDING_COOKIE, "")


def pending_bind(token: str) -> str:
    return f"pending {_hash(token)}"


def session_bind(session_hash: str) -> str:
    return f"session {session_hash}"


# ── Passkeys (WebAuthn) ──────────────────────────────────────────────────────

CHALLENGE_TTL_S = 180
PASSKEYS_PER_USER = 20
PASSKEY_NAME_MAX = 60
NOT_ON_AN_ADDRESS = ("Passkeys need this server's host name with a trusted certificate (such as speech.example.com). "
                     "Browsers don't offer them on an IP address or a page with a certificate warning.")
NOT_ON_HTTP = "Passkeys need HTTPS with a trusted certificate."
NOT_THIS_SERVER = "Passkeys work only on a host name this server serves (OS_ALLOWED_HOSTS)."


@dataclass(frozen=True)
class RelyingParty:
    """The relying party a request's page is: its host name (the RP ID) and origin, or why passkeys aren't offered."""

    rp_id: str = ""
    origin: str = ""
    problem: str = ""

    @property
    def available(self) -> bool:
        return not self.problem


def _forwarded(conn, name: str, hops: int) -> str:
    """The value of a forwarding header the nearest trusted proxy added: the entry ``hops`` from the right, as for
    X-Forwarded-For; entries left of it are the client's."""
    getlist = getattr(conn.headers, "getlist", None)
    lines = getlist(name) if getlist else [conn.headers.get(name, "")]
    entries = [entry.strip() for line in lines for entry in line.split(",") if entry.strip()]
    if not entries:
        return ""
    return entries[-hops] if len(entries) >= hops else entries[0]


def relying_party(conn, settings) -> RelyingParty:
    import ipaddress

    from src.middleware import _allowed_host_patterns, _host_is_allowed, _split_host

    host = conn.headers.get("host", "")
    scheme = "https" if conn.scope.get("scheme") in ("https", "wss") else "http"
    if settings.os_trust_proxy:
        hops = max(1, settings.os_trusted_proxy_hops)
        forwarded_host = _forwarded(conn, "x-forwarded-host", hops)
        forwarded_proto = _forwarded(conn, "x-forwarded-proto", hops).lower()
        if forwarded_host:
            host = forwarded_host
        if forwarded_proto in ("http", "https"):
            scheme = forwarded_proto
    parsed = _split_host(host) if host else None
    if parsed is None:
        return RelyingParty(problem=NOT_ON_AN_ADDRESS)
    name, port = parsed
    try:
        ipaddress.ip_address(name)
        return RelyingParty(problem=NOT_ON_AN_ADDRESS)
    except ValueError:
        pass
    if "*" not in _allowed_host_patterns(settings.os_allowed_hosts) and not _host_is_allowed(name):
        return RelyingParty(problem=NOT_THIS_SERVER)
    local = name == "localhost" or name.endswith(".localhost")
    if scheme != "https" and not local:
        return RelyingParty(problem=NOT_ON_HTTP)
    default = 443 if scheme == "https" else 80
    origin = f"{scheme}://{name}" + (f":{port}" if port is not None and port != default else "")
    return RelyingParty(rp_id=name, origin=origin)


@dataclass(frozen=True)
class Challenge:
    value: bytes
    rp_id: str
    origin: str
    expires: float


class Challenges:
    """WebAuthn challenges, one per (what for, sign-in or session): each works once and only for CHALLENGE_TTL_S."""

    def __init__(self, ttl_s: float = CHALLENGE_TTL_S, max_entries: int = 10_000) -> None:
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._entries: OrderedDict[tuple[str, str], Challenge] = OrderedDict()
        self._lock = threading.Lock()

    def issue(self, purpose: str, bind: str, rp: RelyingParty) -> bytes:
        value = secrets.token_bytes(32)
        now = time.monotonic()
        with self._lock:
            for stale in [k for k, entry in self._entries.items() if entry.expires <= now]:
                del self._entries[stale]
            self._entries.pop((purpose, bind), None)
            while len(self._entries) >= self.max_entries:
                self._entries.popitem(last=False)
            self._entries[(purpose, bind)] = Challenge(value, rp.rp_id, rp.origin, now + self.ttl_s)
        return value

    def take(self, purpose: str, bind: str) -> Challenge | None:
        with self._lock:
            entry = self._entries.pop((purpose, bind), None)
        if entry is None or entry.expires <= time.monotonic():
            return None
        return entry

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


challenges = Challenges()


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def registration_options(rp: RelyingParty, user_id: int, username: str, existing: list[str],
                         challenge: bytes) -> dict[str, Any]:
    from webauthn import generate_registration_options, options_to_json
    from webauthn.helpers import base64url_to_bytes
    from webauthn.helpers.structs import (
        AuthenticatorSelectionCriteria,
        PublicKeyCredentialDescriptor,
        ResidentKeyRequirement,
        UserVerificationRequirement,
    )

    options = generate_registration_options(
        rp_id=rp.rp_id, rp_name=ISSUER, user_name=username, user_display_name=username,
        user_id=f"open-speech {user_id}".encode("ascii"), challenge=challenge, timeout=120_000,
        authenticator_selection=AuthenticatorSelectionCriteria(
            resident_key=ResidentKeyRequirement.DISCOURAGED,
            user_verification=UserVerificationRequirement.DISCOURAGED),
        exclude_credentials=[PublicKeyCredentialDescriptor(id=base64url_to_bytes(cid)) for cid in existing],
    )
    return json.loads(options_to_json(options))


def authentication_options(rp: RelyingParty, credential_ids: list[str], challenge: bytes) -> dict[str, Any]:
    from webauthn import generate_authentication_options, options_to_json
    from webauthn.helpers import base64url_to_bytes
    from webauthn.helpers.structs import PublicKeyCredentialDescriptor, UserVerificationRequirement

    options = generate_authentication_options(
        rp_id=rp.rp_id, challenge=challenge, timeout=120_000,
        allow_credentials=[PublicKeyCredentialDescriptor(id=base64url_to_bytes(cid)) for cid in credential_ids],
        user_verification=UserVerificationRequirement.DISCOURAGED,
    )
    return json.loads(options_to_json(options))


@dataclass(frozen=True)
class NewPasskey:
    credential_id: str
    public_key: bytes
    sign_count: int
    transports: str


def verify_registration(credential: dict[str, Any], challenge: Challenge) -> NewPasskey | None:
    """The passkey a browser's navigator.credentials.create() answer makes, or None when it doesn't verify (another
    challenge, origin or RP ID among others)."""
    from webauthn import verify_registration_response
    from webauthn.helpers.exceptions import WebAuthnException

    try:
        verified = verify_registration_response(
            credential=credential, expected_challenge=challenge.value, expected_rp_id=challenge.rp_id,
            expected_origin=challenge.origin, require_user_verification=False)
    except (WebAuthnException, ValueError, TypeError, KeyError) as exc:
        logger.info("A passkey registration didn't verify: %s", exc)
        return None
    transports = credential.get("response", {}).get("transports") or []
    return NewPasskey(credential_id=b64url(verified.credential_id), public_key=verified.credential_public_key,
                      sign_count=verified.sign_count,
                      transports=",".join(str(t)[:20] for t in transports[:8] if isinstance(t, str)))


def verify_assertion(credential: dict[str, Any], challenge: Challenge, passkey: dict[str, Any]) -> int | None:
    """The new signature count when a navigator.credentials.get() answer verifies for ``passkey``, else None."""
    from webauthn import verify_authentication_response
    from webauthn.helpers.exceptions import WebAuthnException

    if passkey["rp_id"] != challenge.rp_id:
        return None
    try:
        verified = verify_authentication_response(
            credential=credential, expected_challenge=challenge.value, expected_rp_id=challenge.rp_id,
            expected_origin=challenge.origin, credential_public_key=bytes(passkey["public_key"]),
            credential_current_sign_count=passkey["sign_count"], require_user_verification=False)
    except (WebAuthnException, ValueError, TypeError, KeyError) as exc:
        logger.info("A passkey sign-in didn't verify: %s", exc)
        return None
    return verified.new_sign_count


# ── What an account has ──────────────────────────────────────────────────────


def methods_for(store: AuthStore, user_id: int, rp: RelyingParty) -> dict[str, Any]:
    """The second steps an account can use on this page: {methods, passkey_note}. passkey_note says why its passkeys
    aren't offered here, when it has some."""
    methods = []
    totp_row = store.get_totp(user_id)
    if totp_row is not None and totp_row["confirmed"]:
        methods.append("totp")
    keys = store.list_passkeys(user_id)
    usable = rp.available and any(key["rp_id"] == rp.rp_id for key in keys)
    if usable:
        methods.append("passkey")
    if store.count_recovery_codes(user_id):
        methods.append("recovery")
    note = ""
    if keys and not usable:
        hosts = sorted({key["rp_id"] for key in keys})
        note = rp.problem or f"Your passkeys work on {', '.join(hosts)}, not this address."
    return {"methods": methods, "passkey_note": note}


def passkey_view(row: dict[str, Any], rp: RelyingParty) -> dict[str, Any]:
    from src.auth.core import iso

    return {"id": row["id"], "name": row["name"], "host": row["rp_id"], "created_at": iso(row["created_at"]),
            "last_used_at": iso(row["last_used_at"]), "here": rp.available and row["rp_id"] == rp.rp_id}


def status_view(store: AuthStore, user_id: int, rp: RelyingParty) -> dict[str, Any]:
    totp_row = store.get_totp(user_id)
    return {
        "enabled": store.has_two_step(user_id),
        "totp": bool(totp_row and totp_row["confirmed"]),
        "recovery_codes_left": store.count_recovery_codes(user_id),
        "passkeys": [passkey_view(row, rp) for row in store.list_passkeys(user_id)],
        "passkeys_available": rp.available,
        "passkeys_note": rp.problem,
    }


def reset_for_tests() -> None:
    pending.clear()
    challenges.clear()
    code_delay.clear()
    code_limits.clear()
    totp_ceiling.clear()
    with _boxes_lock:
        _boxes.clear()
