"""Accounts and sessions: who a request is, the session cookie, the first admin and the
per-account sign-in delay."""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import math
import re
import secrets
import threading
import time
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from src.auth import passwords
from src.auth.store import AuthStore, get_store

logger = logging.getLogger(__name__)

SESSION_COOKIE = "__Host-os_session"
# A sensitive action (a password change, managing users) asks for the password again after this long.
REAUTH_AFTER_S = 15 * 60
# A session's last use is written at most this often.
TOUCH_EVERY_S = 300
DEFAULT_ADMIN = "admin"
# The default password works this long after the first admin was created, then only the CLI resets it.
DEFAULT_PASSWORD_HOURS = 24
RESET_COMMAND = "docker compose exec -u openspeech open-speech python -m src.auth reset-password admin"
ROLES = ("admin", "member")
USERNAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._@-]{0,63}")
# Headers a reverse proxy adds: a request carrying any of them came through one (or claims to).
FORWARDING_HEADERS = (
    "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "forwarded", "x-real-ip", "cf-connecting-ip",
    "true-client-ip", "x-client-ip",
)
# Loopback aside: private IPv4 (RFC 1918), IPv4 link-local, IPv6 unique local (fc00::/7) and link-local.
_LAN_NETWORKS = tuple(ipaddress.ip_network(net) for net in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "fc00::/7", "fe80::/10",
))


@dataclass(frozen=True)
class Identity:
    """Who a request is: attached to the request as ``scope["state"]["auth"]``."""

    user_id: int | None
    username: str
    role: str
    via: str  # "session", "token" (an API token) or "ticket"
    must_change_password: bool = False
    # What it was signed in with: the session's hash or the API token's id (a ticket carries its issuer's).
    session_hash: str | None = None
    authenticated_at: float | None = None
    token_id: int | None = None

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def as_dict(self) -> dict[str, Any]:
        return {"user_id": self.user_id, "username": self.username, "role": self.role, "via": self.via}


# An API token: os_ and 43 random characters; its first characters are shown to tell tokens apart.
TOKEN_PREFIX = "os_"
TOKEN_SHOWN_CHARS = 11
# A token's last use is written at most this often.
TOKEN_TOUCH_EVERY_S = 60

# Who the request being served is (SecurityMiddleware sets it), for code below the routes.
current_identity: ContextVar[Identity | None] = ContextVar("os_identity", default=None)


def serving_a_member() -> bool:
    identity = current_identity.get()
    return identity is not None and not identity.is_admin


class ModelNotAvailableError(ValueError):
    """A member asked for a model that would have to be downloaded or loaded first: an admin's job."""

    code = "model_not_available"

    def __init__(self, model_id: str) -> None:
        super().__init__(f"The model {model_id!r} isn't downloaded on this server. Ask an admin to download it.")
        self.model_id = model_id


def iso(at: float | None) -> str | None:
    return None if at is None else datetime.fromtimestamp(at, timezone.utc).isoformat().replace("+00:00", "Z")


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8", "surrogatepass")).hexdigest()


# ── The store and the first admin ────────────────────────────────────────────

_prepared_lock = threading.Lock()


def store_for(settings) -> AuthStore:
    """The auth store at settings.auth_db_path, with the first admin created when it has no account."""
    store = get_store(settings.auth_db_path)
    if not store.prepared:
        with _prepared_lock:
            if not store.prepared:
                ensure_first_admin(store)
                passwords.dummy_hash()  # computed now, so the first unknown name takes no longer than a known one
                store.prepared = True
    return store


def ensure_first_admin(store: AuthStore) -> bool:
    """With no account at all, create ``admin`` with the password ``admin``, which must be changed at the first
    sign-in and works only from this machine or the LAN. Returns whether it was created."""
    if store.user_count():
        return False
    store.create_user(DEFAULT_ADMIN, passwords.hash_password(passwords.DEFAULT_ADMIN_PASSWORD), "admin",
                      now=time.time(), must_change_password=True, default_password=True)
    logger.warning(
        "Created the first account %r with the default password (the same as the name). Sign in from this machine "
        "or the local network, not through a reverse proxy, and choose a new password; until then nothing else "
        "works.", DEFAULT_ADMIN,
    )
    return True


def check_username(value: object) -> str | None:
    if not isinstance(value, str) or not USERNAME.fullmatch(value):
        return ("The user name needs 1 to 64 characters: letters, digits and . _ @ -, starting with a letter or "
                "digit.")
    return None


def user_view(row: dict[str, Any], two_step: bool = False) -> dict[str, Any]:
    return {
        "id": row["id"],
        "username": row["username"],
        "role": row["role"],
        "disabled": bool(row["disabled"]),
        "must_change_password": bool(row["must_change_password"]),
        "two_step": two_step,
        "created_at": iso(row["created_at"]),
        "password_changed_at": iso(row["password_changed_at"]),
    }


# ── Sessions ─────────────────────────────────────────────────────────────────


def new_session(store: AuthStore, settings, user_id: int, *, user_agent: str, ip: str) -> str:
    """Create a session and return its token; only the token's SHA-256 is stored."""
    now = time.time()
    store.prune_sessions(now, settings.os_session_idle_days * 86400)
    token = secrets.token_urlsafe(32)
    store.create_session(
        id_hash=token_hash(token), public_id=secrets.token_hex(8), user_id=user_id, now=now,
        expires_at=now + settings.os_session_max_days * 86400, user_agent=user_agent[:300], ip=ip[:100],
    )
    return token


def resolve_session(store: AuthStore, settings, token: str) -> Identity | None:
    """The identity a session token stands for, or None for an unknown, expired or disabled one."""
    if not token or len(token) > 200:
        return None
    return _session_identity(store, settings, token_hash(token))


def _session_identity(store: AuthStore, settings, id_hash: str) -> Identity | None:
    row = store.get_session(id_hash)
    if row is None:
        return None
    now = time.time()
    if row["expires_at"] <= now or row["last_seen_at"] + settings.os_session_idle_days * 86400 <= now:
        store.delete_session(id_hash)
        return None
    user = store.get_user(row["user_id"])
    if user is None or user["disabled"]:
        return None
    if now - row["last_seen_at"] >= TOUCH_EVERY_S:
        store.touch_session(id_hash, now)
    return Identity(
        user_id=user["id"], username=user["username"], role=user["role"], via="session",
        must_change_password=bool(user["must_change_password"]), session_hash=id_hash,
        authenticated_at=row["authenticated_at"],
    )


def new_token() -> str:
    return TOKEN_PREFIX + secrets.token_urlsafe(32)


def resolve_token(store: AuthStore, token: str) -> Identity | None:
    """The account an API token stands for, or None for an unknown, revoked or expired one, or a disabled user."""
    if not token.startswith(TOKEN_PREFIX) or len(token) > 200:
        return None
    row = store.find_token(token_hash(token))
    if row is None:
        return None
    now = time.time()
    if row["expires_at"] is not None and row["expires_at"] <= now:
        return None
    identity = identity_for_user(store, row["user_id"], "token")
    if identity is None:
        return None
    if row["last_used_at"] is None or now - row["last_used_at"] >= TOKEN_TOUCH_EVERY_S:
        store.touch_token(row["id"], now)
    return replace(identity, token_id=row["id"])


def still_signed_in(store: AuthStore, settings, identity: Identity) -> bool:
    """Whether the session or API token ``identity`` was signed in with still stands for the same account and role:
    an open WebSocket asks from time to time. An open one counts as its session's use."""
    if identity.session_hash is not None:
        current = _session_identity(store, settings, identity.session_hash)
    elif identity.token_id is not None:
        row = store.get_token(identity.token_id)
        expired = row is not None and row["expires_at"] is not None and row["expires_at"] <= time.time()
        current = None if row is None or expired else identity_for_user(store, row["user_id"], "token")
    else:
        return True
    return current is not None and (current.user_id, current.role) == (identity.user_id, identity.role)


def token_view(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "prefix": row["prefix"],
        "user_id": row["user_id"],
        "username": row.get("username"),
        "created_at": iso(row["created_at"]),
        "last_used_at": iso(row["last_used_at"]),
        "expires_at": iso(row["expires_at"]),
    }


def identity_for_user(store: AuthStore, user_id: int, via: str) -> Identity | None:
    user = store.get_user(user_id)
    if user is None or user["disabled"]:
        return None
    return Identity(user_id=user["id"], username=user["username"], role=user["role"], via=via,
                    must_change_password=bool(user["must_change_password"]))


def session_cookie(token: str, max_age_s: int) -> str:
    return f"{SESSION_COOKIE}={token}; Max-Age={max_age_s}; Path=/; Secure; HttpOnly; SameSite=Strict"


def cleared_cookie() -> str:
    return f"{SESSION_COOKIE}=; Max-Age=0; Path=/; Secure; HttpOnly; SameSite=Strict"


def session_token(conn) -> str:
    return conn.cookies.get(SESSION_COOKIE, "")


# ── Known devices ────────────────────────────────────────────────────────────

# A browser that signed in to an account keeps a random token for that account in this cookie, as "<user id>.<token>"
# pairs joined by "~", the most recent first; only each token's SHA-256 is stored, with its account. No two accounts
# share a token, and an account's token is new at each of its sign-ins.
DEVICE_COOKIE = "__Host-os_device"
DEVICES_PER_ACCOUNT = 20
# Accounts one browser is known to; a new one pushes out the one that signed in there longest ago.
ACCOUNTS_PER_DEVICE = 10
# A known device not used for this long is forgotten.
DEVICE_DAYS = 365
_DEVICE_PAIR = re.compile(r"([1-9][0-9]{0,9})\.([A-Za-z0-9_-]{32,64})")


def device_cookie(value: str) -> str:
    return f"{DEVICE_COOKIE}={value}; Max-Age={DEVICE_DAYS * 86400}; Path=/; Secure; HttpOnly; SameSite=Strict"


def device_tokens(conn) -> dict[int, str]:
    """The browser's device token for each account it holds one for, the most recent first."""
    value = conn.cookies.get(DEVICE_COOKIE, "")
    tokens: dict[int, str] = {}
    for pair in value.split("~")[:ACCOUNTS_PER_DEVICE] if len(value) <= 1200 else []:
        match = _DEVICE_PAIR.fullmatch(pair)
        if match and int(match.group(1)) not in tokens:
            tokens[int(match.group(1))] = match.group(2)
    return tokens


def device_hash(conn, user_id: int | None) -> str | None:
    """The SHA-256 of the device token the request's browser holds for the account, or None."""
    token = device_tokens(conn).get(user_id) if user_id is not None else None
    return token_hash(token) if token else None


def known_device(store: AuthStore, conn, user_id: int) -> bool:
    """Whether the request comes from a browser that signed in to this account before."""
    id_hash = device_hash(conn, user_id)
    if id_hash is None:
        return False
    row = store.find_device(user_id, id_hash)
    return row is not None and time.time() - row["last_used_at"] < DEVICE_DAYS * 86400


def remember_device(store: AuthStore, conn, user_id: int, *, user_agent: str) -> str:
    """Mark the browser of a successful sign-in as known to the account with a new token (in place of the one it held
    for the account, which stops working); the cookie to send. The browser's tokens for other accounts are kept while
    they are still known; nothing the browser sent is ever taken as a token."""
    now = time.time()
    store.prune_devices(now - DEVICE_DAYS * 86400)
    held = device_tokens(conn)
    old = held.pop(user_id, None)
    token = secrets.token_urlsafe(32)
    store.remember_device(user_id=user_id, id_hash=token_hash(token), replaces=token_hash(old) if old else None,
                          now=now, user_agent=user_agent[:300], cap=DEVICES_PER_ACCOUNT)
    pairs = [f"{user_id}.{token}"] + [f"{uid}.{other}" for uid, other in held.items()
                                      if store.find_device(uid, token_hash(other)) is not None]
    return device_cookie("~".join(pairs[:ACCOUNTS_PER_DEVICE]))


def device_view(row: dict[str, Any], current_hash: str | None) -> dict[str, Any]:
    return {
        "id": row["id"],
        "created_at": iso(row["created_at"]),
        "last_used_at": iso(row["last_used_at"]),
        "user_agent": row["user_agent"],
        "current": row["id_hash"] == current_hash,
    }


# ── Where a request comes from ───────────────────────────────────────────────


def is_lan_address(host: str) -> bool:
    """Loopback, private IPv4, link-local or IPv6 unique local; never a name."""
    try:
        address = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_loopback or any(address in network for network in _LAN_NETWORKS)


def came_through_proxy(conn, settings) -> bool:
    return settings.os_trust_proxy or any(name in conn.headers for name in FORWARDING_HEADERS)


def host_is_local_name(conn) -> bool:
    """The page asked for this server by an IP address, localhost, a .local name or a one-word name."""
    name = _host_name(conn).rstrip(".")
    if not name:
        return False
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        pass
    return "." not in name or name.endswith((".local", ".localhost")) or name == "localhost"


def default_password_problem(conn, settings, user: dict[str, Any]) -> str | None:
    """Why the first admin's default password is refused here, or None. It works only straight from this machine or
    the LAN (no reverse proxy, no forwarding header, OS_TRUST_PROXY off, a LAN client address, a Host that is an IP
    address or a local name), and only within DEFAULT_PASSWORD_HOURS of the account's creation."""
    if came_through_proxy(conn, settings):
        return "through a reverse proxy (a forwarding header, or OS_TRUST_PROXY on)"
    client = getattr(conn, "client", None)
    if not client or not is_lan_address(client.host):
        return "from an address outside the local network"
    if not host_is_local_name(conn):
        return "for a host name that isn't an IP address, localhost, a .local or a one-word name"
    if time.time() - float(user["created_at"]) > DEFAULT_PASSWORD_HOURS * 3600:
        return f"more than {DEFAULT_PASSWORD_HOURS} hours after the account was created"
    return None


def _host_name(conn) -> str:
    host = conn.headers.get("host", "")
    if host.startswith("["):
        return host[1:].partition("]")[0].lower()
    return host.rpartition(":")[0].lower() if host.count(":") == 1 else host.lower()


def is_secure_transport(conn, settings) -> bool:
    """HTTPS, as the server sees it or (OS_TRUST_PROXY on) as the proxy's X-Forwarded-Proto says; or a page on
    localhost, where browsers keep a Secure cookie over plain HTTP."""
    if conn.scope.get("scheme") in ("https", "wss"):
        return True
    if settings.os_trust_proxy:
        proto = conn.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
        if proto == "https":
            return True
    name = _host_name(conn)
    if name == "localhost" or name.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


# ── The sign-in delays ───────────────────────────────────────────────────────


class LoginThrottle:
    """A growing delay per key after failed sign-ins: none for the first ``free`` failures, then 1, 2, 4 ... seconds
    up to ``max_delay_s`` before the next try. Never a hard lock; a success resets it. Keys are counted whether or
    not the account exists."""

    def __init__(self, free: int = 3, max_delay_s: float = 60.0, forget_after_s: float = 3600.0,
                 max_tracked: int = 10_000) -> None:
        self.free = free
        self.max_delay_s = max_delay_s
        self.forget_after_s = forget_after_s
        self.max_tracked = max_tracked
        # name -> (count, monotonic time of the last), least recently failed first
        self._failures: OrderedDict[str, tuple[int, float]] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _key(name: str) -> str:
        return name.strip().casefold()[:200]

    def _delay(self, count: int) -> float:
        return 0.0 if count < self.free else min(self.max_delay_s, 2.0 ** min(count - self.free, 30))

    def retry_after(self, name: str) -> int | None:
        key = self._key(name)
        with self._lock:
            entry = self._failures.get(key)
            if entry is not None and time.monotonic() - entry[1] > self.forget_after_s:
                del self._failures[key]
                entry = None
        if entry is None:
            return None
        count, last = entry
        remaining = last + self._delay(count) - time.monotonic()
        return math.ceil(remaining) if remaining > 0 else None

    def record_failure(self, name: str) -> int:
        """Count a failure; the failures counted for ``name`` so far."""
        now = time.monotonic()
        key = self._key(name)
        with self._lock:
            if key not in self._failures and len(self._failures) >= self.max_tracked:
                for stale in [k for k, (_, last) in self._failures.items() if now - last > self.forget_after_s]:
                    del self._failures[stale]
                if len(self._failures) >= self.max_tracked:
                    self._failures.popitem(last=False)   # the least recently failed: never one under attack
            count, last = self._failures.get(key, (0, now))
            if now - last > self.forget_after_s:
                count = 0
            self._failures[key] = (count + 1, now)
            self._failures.move_to_end(key)
            return count + 1

    def reset(self, name: str) -> None:
        with self._lock:
            self._failures.pop(self._key(name), None)

    def clear(self) -> None:
        with self._lock:
            self._failures.clear()


# Per address and account name: the one most guessing meets, and which can't keep a name out for anyone else.
login_throttle = LoginThrottle()
# Per account name, whatever the address: a high ceiling for guessing spread over many addresses, which logs a
# warning when it is reached, and then a short delay only. A known device skips it.
NAME_CEILING = 100
name_throttle = LoginThrottle(free=NAME_CEILING, max_delay_s=5.0)


def throttle_key(ip: str, name: str) -> str:
    return f"{ip}|{name.strip().casefold()[:200]}"
