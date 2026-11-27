"""Security middleware — Host and Origin checks, CORS, accounts (sessions and API tokens), rate limiting, body size,
headers."""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import logging
import random
import re
import secrets
import socket
import threading
import time
from collections import OrderedDict
from dataclasses import replace
from functools import lru_cache
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import HTTPConnection
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.auth import core as accounts
from src.auth import policy as route_policies
from src.auth.limits import CREDENTIAL, sign_in_limits
from src.config import settings
from src.reader.media import MEDIA_PREFIX as READER_MEDIA_PREFIX

logger = logging.getLogger(__name__)

MB = 1024 * 1024


def _routed_path(scope: Scope) -> str:
    """The path the router matches: scope["path"] without root_path.

    Never use request.url for security decisions: Starlette rebuilds it from the Host header,
    so a Host such as "lan-box/web/?" would make any route look like /web/.
    """
    path = scope.get("path", "")
    root_path = scope.get("root_path", "")
    if root_path and path.startswith(root_path) and path[len(root_path):len(root_path) + 1] in ("", "/"):
        return path[len(root_path):]
    return path


# (status code, message, extra headers[, code]) of a refused request.
_Refusal = tuple


def _error(status_code: int, message: str, headers: dict[str, str] | None = None, code: str | None = None
           ) -> JSONResponse:
    error = {"message": message} if code is None else {"message": message, "code": code}
    return JSONResponse(status_code=status_code, content={"error": error}, headers=headers)


def request_identity(conn: HTTPConnection) -> accounts.Identity | None:
    """Who the request is (SecurityMiddleware attached it); None for an anonymous request to a public route."""
    state = conn.scope.get("state")
    return state.get("auth") if isinstance(state, dict) else None


def _attach_identity(scope: Scope, identity: accounts.Identity | None) -> None:
    accounts.current_identity.set(identity)
    if identity is not None:
        state = scope.get("state")
        if not isinstance(state, dict):
            state = scope["state"] = {}
        state["auth"] = identity


# Paths the rate limit leaves alone (health, docs, web UI static assets, signed Reader audio links)
AUTH_EXEMPT_PATHS = frozenset({
    "/health",
    "/docs",
    "/openapi.json",
    "/redoc",
    "/web",
})


def _is_auth_exempt(path: str) -> bool:
    """The web app's files, /health, the API schema and signed Reader audio links (each checks its own signature)."""
    if path in AUTH_EXEMPT_PATHS:
        return True
    if path.startswith("/web/") or path.startswith("/static/"):
        return True
    return path.startswith(READER_MEDIA_PREFIX)


def _bearer_token(auth_header: str) -> str | None:
    # The auth-scheme is case-insensitive (RFC 7235 section 2.1).
    scheme, _, token = auth_header.partition(" ")
    return token.strip() if scheme.lower() == "bearer" else None


# ---------------------------------------------------------------------------
# WebSocket tickets (browsers cannot set an Authorization header on a WebSocket)
# ---------------------------------------------------------------------------

WS_TICKET_TTL_S = 60
# Tickets one account may hold at once; a new one pushes out its own oldest.
WS_TICKETS_PER_USER = 20


class WebSocketTickets:
    """Single-use, short-lived WebSocket credentials, kept in memory. Each ticket carries the identity it was issued
    to. Every account has its own list, so one account's tickets never push out another's; the shared key (or no
    auth) is one list of up to ``max_tickets``."""

    def __init__(self, ttl_s: float = WS_TICKET_TTL_S, max_tickets: int = 1000,
                 max_per_user: int = WS_TICKETS_PER_USER):
        self.ttl_s = ttl_s
        self.max_tickets = max_tickets
        self.max_per_user = max_per_user
        # owner -> {ticket: (expiry, identity)}; every ticket lives equally long, so insertion order is expiry order.
        self._owners: dict[object, OrderedDict[str, tuple[float, accounts.Identity | None]]] = {}
        self._owner_of: dict[str, object] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _owner(identity: accounts.Identity | None) -> object:
        if identity is None or identity.user_id is None:
            return None if identity is None else identity.via
        return identity.user_id

    def issue(self, identity: accounts.Identity | None = None) -> str:
        now = time.monotonic()
        owner = self._owner(identity)
        ticket = secrets.token_urlsafe(32)
        with self._lock:
            tickets = self._owners.setdefault(owner, OrderedDict())
            cap = self.max_per_user if isinstance(owner, int) else self.max_tickets
            while tickets and (len(tickets) >= cap or next(iter(tickets.values()))[0] <= now):
                old, _ = tickets.popitem(last=False)
                self._owner_of.pop(old, None)
            tickets[ticket] = (now + self.ttl_s, identity)
            self._owner_of[ticket] = owner
        return ticket

    def take(self, ticket: str) -> tuple[bool, accounts.Identity | None]:
        """(valid, the identity it was issued to). A ticket works once, also when two handshakes race for it."""
        with self._lock:
            if ticket not in self._owner_of:
                return False, None
            owner = self._owner_of.pop(ticket)
            tickets = self._owners.get(owner, {})
            expiry, identity = tickets.pop(ticket, (0.0, None))
            if not tickets:
                self._owners.pop(owner, None)
        return time.monotonic() < expiry, identity

    def redeem(self, ticket: str) -> bool:
        return self.take(ticket)[0]

    def clear(self) -> None:
        with self._lock:
            self._owners.clear()
            self._owner_of.clear()


_ws_tickets = WebSocketTickets()


def create_auth_router() -> APIRouter:
    from src.auth.routes import create_router as create_account_router

    router = APIRouter()

    @router.post("/api/auth/ws-ticket")
    async def issue_ws_ticket(request: Request):
        """A one-time ?ticket= for a WebSocket connection; the middleware has already checked the caller."""
        return {"ticket": _ws_tickets.issue(request_identity(request)), "expires_in": WS_TICKET_TTL_S}

    router.include_router(create_account_router(get_settings=lambda: settings))
    return router


def verify_ws_signed_in(websocket: WebSocket) -> bool:
    """Whether SecurityMiddleware found who the WebSocket is (a session cookie, an API token or a ticket)."""
    return request_identity(websocket) is not None


# ---------------------------------------------------------------------------
# Host and Origin checks (DNS rebinding, cross-site requests)
# ---------------------------------------------------------------------------

# RFC 9110 7.2: uri-host [ ":" port ]. Anything else (a path, "?", "#", "@", spaces) is malformed.
# An empty port is allowed and means the default one (RFC 3986 3.2.3).
_HOST_RE = re.compile(
    r"(?:\[(?P<ipv6>[0-9A-Fa-f:.]+)\]|(?P<name>[A-Za-z0-9_](?:[A-Za-z0-9_.-]*[A-Za-z0-9_])?\.?))"
    r"(?::(?P<port>[0-9]{0,5}))?"
)
# Names a public DNS rebinding attack cannot use.
_LAN_SUFFIXES = (".localhost", ".local", ".lan", ".home.arpa", ".internal")
_DEFAULT_PORTS = {"http": 80, "https": 443}
# One warning each, so scanner garbage cannot hide the refusal of a real name.
_host_warning_logged = False
_malformed_host_warning_logged = False


def _split_host(value: str) -> tuple[str, int | None] | None:
    """(hostname, port) of a Host header value, or None when it is malformed."""
    match = _HOST_RE.fullmatch(value)
    if match is None:
        return None
    port = int(match["port"]) if match["port"] else None
    if port is not None and port > 65535:
        return None
    if match["ipv6"] is not None:
        try:
            hostname = str(ipaddress.IPv6Address(match["ipv6"]))
        except ValueError:
            return None
    else:
        hostname = match["name"].lower().rstrip(".")
    return hostname, port


@lru_cache(maxsize=1)
def _machine_names() -> frozenset[str]:
    """This machine's hostname and FQDN. getfqdn() may wait on reverse DNS, so SecurityMiddleware
    looks them up in a worker thread at startup, before the event loop serves requests."""
    names = set()
    for lookup in (socket.gethostname, socket.getfqdn):
        try:
            names.add(lookup().lower().rstrip("."))
        except OSError:
            pass
    return frozenset(name for name in names if name)


@lru_cache(maxsize=8)
def _allowed_host_patterns(raw: str) -> tuple[str, ...]:
    patterns = []
    for entry in raw.split(","):
        entry = entry.strip().lower()
        if entry.startswith("*") or not entry:
            patterns.append(entry)
            continue
        parsed = _split_host(entry)
        patterns.append(parsed[0] if parsed else entry)
    return tuple(pattern for pattern in patterns if pattern)


def _host_is_allowed(hostname: str) -> bool:
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        pass
    # Single-label names (LAN machine names, "localhost", "testserver") and LAN-only suffixes.
    if "." not in hostname or hostname.endswith(_LAN_SUFFIXES):
        return True
    for pattern in _allowed_host_patterns(settings.os_allowed_hosts):
        if hostname == pattern or (pattern.startswith("*.") and hostname.endswith(pattern[1:])):
            return True
    return hostname in _machine_names()


def _host_problem(scope: Scope) -> str | None:
    """Why the request's Host header is refused, or None when it is acceptable."""
    if "*" in _allowed_host_patterns(settings.os_allowed_hosts):
        return None
    hosts = [value.decode("latin-1") for name, value in scope.get("headers", ()) if name == b"host"]
    if not hosts:
        return None  # HTTP/1.0 without Host: not a browser, so not a DNS rebinding attack
    # RFC 9112 3.2: a request with more than one Host line or an invalid one gets 400.
    parsed = _split_host(hosts[0]) if len(hosts) == 1 else None
    if parsed is not None and _host_is_allowed(parsed[0]):
        return None
    global _host_warning_logged, _malformed_host_warning_logged
    if parsed is None:
        if not _malformed_host_warning_logged:
            _malformed_host_warning_logged = True
            logger.warning(
                "Refused a request with a malformed Host header %r. Later malformed Host headers are not logged.",
                ", ".join(hosts),
            )
        return "Invalid Host header"
    if not _host_warning_logged:
        _host_warning_logged = True
        logger.warning(
            "Refused a request for Host %r. Add the name to OS_ALLOWED_HOSTS (comma-separated; "
            "'*.example.com' works, '*' turns the check off) to serve it. Later refusals are not logged.",
            hosts[0],
        )
    return "Host not allowed. Add it to OS_ALLOWED_HOSTS on the server."


@lru_cache(maxsize=8)
def _origin_list(raw: str) -> tuple[str, ...]:
    return tuple(o.strip().rstrip("/").lower() for o in raw.split(",") if o.strip())


def _is_same_origin(origin: str, host_header: str | None) -> bool:
    """True when the browser's Origin names this server as the client addressed it (its Host)."""
    try:
        parts = urlsplit(origin)
        origin_port = parts.port
    except ValueError:
        return False
    host = _split_host(host_header) if host_header else None
    if parts.scheme not in _DEFAULT_PORTS or not parts.hostname or host is None:
        return False
    origin_host = parts.hostname.lower().rstrip(".")
    if ":" in origin_host:
        try:
            origin_host = str(ipaddress.IPv6Address(origin_host))
        except ValueError:
            return False
    default_port = _DEFAULT_PORTS[parts.scheme]
    return host[0] == origin_host and (host[1] or default_port) == (origin_port or default_port)


def _origin_allowed(origin: str, host_header: str | None, allowed: tuple[str, ...]) -> bool:
    return "*" in allowed or origin.rstrip("/").lower() in allowed or _is_same_origin(origin, host_header)


_STATE_CHANGING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _is_cross_site_write(conn: HTTPConnection) -> bool:
    """A browser write sent by a page that is neither this server's own nor in OS_CORS_ORIGINS."""
    if conn.scope["method"] not in _STATE_CHANGING_METHODS:
        return False
    allowed = _origin_list(settings.os_cors_origins)
    origin = conn.headers.get("origin")
    if origin:
        return not _origin_allowed(origin, conn.headers.get("host"), allowed)
    # SDKs and curl send no Origin; a browser that omits it still reports a cross-site sender.
    return "*" not in allowed and conn.headers.get("sec-fetch-site", "").lower() == "cross-site"


def verify_ws_origin(websocket: WebSocket) -> bool:
    """Accept a WebSocket Origin that is this server's own or listed in OS_WS_ALLOWED_ORIGINS.

    Non-browser clients (SDK, Home Assistant, CLI tools) send no Origin and are accepted;
    browsers always send one.
    """
    origin = websocket.headers.get("origin")
    if not origin:
        return True
    return _origin_allowed(origin, websocket.headers.get("host"), _origin_list(settings.os_ws_allowed_origins))


# A refused WebSocket is accepted and then closed with one of these codes and reasons: closed before accept(), a
# browser sees only 1006 and no reason. 4000-4999 are the application's codes (RFC 6455 section 7.4.2).
WS_CLOSE_FEATURE_OFF = 4004
WS_CLOSE_ORIGIN = 1008
WS_CLOSE_KEY = 4001
WS_ORIGIN_REFUSED = "Origin not allowed. List it in OS_WS_ALLOWED_ORIGINS to allow it."
WS_LOGIN_REFUSED = "Sign in to continue"


def _first_offered_subprotocol(scope: Scope) -> str | None:
    """The first subprotocol the client offered, or None. A browser fails a handshake that offered some and whose
    answer names none (WHATWG WebSockets, "establish a WebSocket connection"), and then sees only 1006, so a refusal
    accepts with one of them."""
    return next((name for name in scope.get("subprotocols") or () if name), None)


async def refuse_websocket(websocket: WebSocket, code: int, reason: str) -> None:
    """Accept, then close at once with the code and reason; nothing is read or started."""
    await websocket.accept(subprotocol=_first_offered_subprotocol(websocket.scope))
    await websocket.close(code=code, reason=reason)


async def _accept_and_close(scope: Scope, receive: Receive, send: Send, code: int, reason: str) -> None:
    """refuse_websocket for the middleware, which has the ASGI calls and no WebSocket."""
    if (await receive())["type"] == "websocket.connect":
        await send({"type": "websocket.accept", "subprotocol": _first_offered_subprotocol(scope)})
        await send({"type": "websocket.close", "code": code, "reason": reason})


# ---------------------------------------------------------------------------
# Rate Limiting (token bucket per IP)
# ---------------------------------------------------------------------------

def client_ip(conn: HTTPConnection) -> str:
    """Client address. Only trusts X-Forwarded-For when OS_TRUST_PROXY=true."""
    client = getattr(conn, "client", None)
    peer = client.host if client else "unknown"
    if not settings.stt_trust_proxy:
        return peer
    # RFC 9110 5.3: repeated field lines are one comma-joined list. Each proxy appends the address
    # it saw, so the entry OS_TRUSTED_PROXY_HOPS from the right is the one the nearest trusted
    # proxy reported; entries left of it are client-supplied.
    entries = [
        entry.strip()
        for line in conn.headers.getlist("x-forwarded-for")
        for entry in line.split(",")
        if entry.strip()
    ]
    if not entries:
        return peer
    hops = max(1, settings.os_trusted_proxy_hops)
    return entries[-hops] if len(entries) >= hops else entries[0]


class RateLimiter:
    """Simple in-memory token bucket rate limiter per IP address."""

    def __init__(self, requests_per_minute: int, burst: int | None = None):
        self.rate = requests_per_minute / 60.0  # tokens per second
        self.burst = burst or requests_per_minute  # max bucket size
        self._buckets: dict[str, tuple[float, float]] = {}  # ip -> (tokens, last_time)

    def _get_client_ip(self, request: HTTPConnection) -> str:
        return client_ip(request)

    def check(self, request: HTTPConnection) -> tuple[bool, dict[str, str]]:
        """Check if request is allowed. Returns (allowed, headers)."""
        ip = self._get_client_ip(request)
        now = time.monotonic()

        if ip in self._buckets:
            tokens, last_time = self._buckets[ip]
            elapsed = now - last_time
            tokens = min(self.burst, tokens + elapsed * self.rate)
        else:
            tokens = float(self.burst)

        headers = {
            "X-RateLimit-Limit": str(self.burst),
            "X-RateLimit-Remaining": str(max(0, int(tokens) - 1)),
        }

        if tokens >= 1.0:
            self._buckets[ip] = (tokens - 1.0, now)
            allowed = True
            headers["X-RateLimit-Remaining"] = str(max(0, int(tokens) - 1))
        else:
            self._buckets[ip] = (tokens, now)
            retry_after = (1.0 - tokens) / self.rate
            headers["Retry-After"] = str(int(retry_after) + 1)
            headers["X-RateLimit-Remaining"] = "0"
            allowed = False

        # Probabilistic cleanup (~1% of requests) to prevent unbounded growth
        if random.random() < 0.01:
            self.cleanup()

        return allowed, headers

    def cleanup(self, max_age: float = 3600.0) -> None:
        """Remove stale entries older than max_age seconds."""
        now = time.monotonic()
        stale = [ip for ip, (_, t) in self._buckets.items() if now - t > max_age]
        for ip in stale:
            del self._buckets[ip]


# Global rate limiter instance
_rate_limiter: RateLimiter | None = None


def get_rate_limiter() -> RateLimiter | None:
    """Get or create the rate limiter (lazy init)."""
    global _rate_limiter
    if settings.stt_rate_limit <= 0:
        return None
    if _rate_limiter is None:
        _rate_limiter = RateLimiter(
            requests_per_minute=settings.stt_rate_limit,
            burst=settings.stt_rate_limit_burst or settings.stt_rate_limit,
        )
    return _rate_limiter


def reset_security_state_for_tests() -> None:
    """Forget rate-limit buckets, failed-auth counts, WebSocket tickets, pending sign-ins and passkey challenges,
    and the one-time Host warnings."""
    global _rate_limiter, _host_warning_logged, _malformed_host_warning_logged
    _rate_limiter = None
    _host_warning_logged = False
    _malformed_host_warning_logged = False
    _ws_tickets.clear()
    accounts.login_throttle.clear()
    accounts.name_throttle.clear()
    sign_in_limits.clear()
    from src.auth import twostep

    twostep.reset_for_tests()


# ---------------------------------------------------------------------------
# Request body size
# ---------------------------------------------------------------------------

# Room for multipart part headers and form fields next to the file itself.
_FORM_OVERHEAD_BYTES = MB
# JSON carries uploads as base64 (4/3 of the bytes) next to a few small fields.
_JSON_OVERHEAD_BYTES = 64 * 1024


class _BodyTooLarge(HTTPException):
    """Raised from receive(); FastAPI re-raises HTTPException from body parsing as it is."""


def _body_limit(path: str, content_type: str) -> tuple[int, int]:
    """(largest accepted body in bytes, the configured limit in MB) for a request.

    Routes still apply their own exact limits; this one bounds how much is read before they can.
    """
    if path == "/v1/reader/documents":
        limit_mb = settings.reader_max_upload_mb
    elif path == "/v1/audio/transcriptions/batch":
        # Several files, each up to OS_MAX_UPLOAD_MB, up to OS_BATCH_MAX_TOTAL_MB together.
        limit_mb = max(settings.os_max_upload_mb, settings.os_batch_max_total_mb)
    elif path == "/api/server/certificate":
        # Two PEM files of at most 256 KB each (src/tls.py).
        limit_mb = 1
    else:
        limit_mb = settings.os_max_upload_mb
    form_limit = limit_mb * MB + _FORM_OVERHEAD_BYTES
    media_type = content_type.split(";", 1)[0].strip().lower()
    if media_type == "application/json" or media_type.endswith("+json"):
        # Never below the form allowance: the Reader takes its text limit plus 1 MB of JSON.
        return max(limit_mb * MB * 4 // 3 + _JSON_OVERHEAD_BYTES, form_limit), limit_mb
    return form_limit, limit_mb


# ---------------------------------------------------------------------------
# Response headers
# ---------------------------------------------------------------------------

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
    "X-Frame-Options": "DENY",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Permissions-Policy": "microphone=(self), camera=(), geolocation=()",
}
# Only for the web UI: Swagger UI on /docs and /redoc loads its scripts from a CDN.
WEB_UI_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; media-src 'self' blob: data:; connect-src 'self'; "
    "font-src 'self'; manifest-src 'self'; object-src 'none'; base-uri 'none'; "
    "form-action 'self'; frame-ancestors 'none'"
)
# A Host header as it may stand in a CSP source: a name or address and an optional port.
_CSP_HOST = re.compile(r"[A-Za-z0-9.-]+(:[0-9]{1,5})?|\[[0-9A-Fa-f:.]+\](:[0-9]{1,5})?")


def web_ui_csp(host: str) -> str:
    """WEB_UI_CSP with WebSockets allowed to the page's own host (ws: and wss:) and no other: 'self' covers them
    in current browsers, and naming the host covers the rest."""
    if not _CSP_HOST.fullmatch(host or ""):
        return WEB_UI_CSP
    return WEB_UI_CSP.replace("connect-src 'self';", f"connect-src 'self' ws://{host} wss://{host};")


def hardening_headers() -> dict[str, str]:
    """SECURITY_HEADERS when OS_SECURITY_HEADERS is on, for a response sent outside SecurityMiddleware.

    Starlette sends the catch-all 500 handler's response from ServerErrorMiddleware, outside every user
    middleware. It is JSON, so it never needs the web UI's CSP.
    """
    return dict(SECURITY_HEADERS) if settings.os_security_headers else {}


def cors_headers(request_headers: Headers) -> dict[str, str]:
    """The CORS headers SecurityMiddleware's CORSMiddleware adds to a simple response, for one sent outside it.

    As Starlette's CORSMiddleware.send for the current OS_CORS_ORIGINS: a listed origin gets itself, credentials
    and ``Vary: Origin``; ``*`` gets ``*`` without credentials, or the origin itself when the request has a cookie.
    CORS off, no Origin, or an origin not listed: none.
    """
    origins = _origin_list(settings.os_cors_origins)
    origin = request_headers.get("origin")
    if not origins or origin is None:
        return {}
    if "*" in origins:
        if "cookie" in request_headers:
            return {"Access-Control-Allow-Origin": origin, "Vary": "Origin"}
        return {"Access-Control-Allow-Origin": "*"}
    if origin in origins:
        return {"Access-Control-Allow-Origin": origin, "Access-Control-Allow-Credentials": "true", "Vary": "Origin"}
    return {}


def _is_web_ui_path(path: str) -> bool:
    return path == "/web" or path.startswith(("/web/", "/static/"))


def _with_security_headers(path: str, send: Send, host: str = "") -> Send:
    async def send_with_headers(message: Message) -> None:
        if message["type"] == "http.response.start":
            headers = MutableHeaders(scope=message)
            for name, value in SECURITY_HEADERS.items():
                headers.setdefault(name, value)
            if _is_web_ui_path(path) and headers.get("content-type", "").startswith("text/html"):
                headers.setdefault("Content-Security-Policy", web_ui_csp(host))
        await send(message)

    return send_with_headers


# ---------------------------------------------------------------------------
# Combined Security Middleware
# ---------------------------------------------------------------------------

class SecurityMiddleware:
    """Pure ASGI middleware for HTTP and WebSocket scopes.

    HTTP: Host check -> CORS -> cross-site write guard -> who the request is (a session cookie or an API token) and
    the route's policy -> rate limit -> body size. WebSocket handshakes get the Host and Origin checks and the same
    account check (a cookie, a token or a ticket) before the route runs. Settings are read per request.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self._cors: tuple[tuple[str, ...], ASGIApp] | None = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            await self._http(scope, receive, send)
        elif scope["type"] == "websocket":
            await self._websocket(scope, receive, send)
        else:
            if scope["type"] == "lifespan":
                # The Host check needs these; looking them up per request would block the event loop.
                await run_in_threadpool(_machine_names)
            await self.app(scope, receive, send)

    async def _http(self, scope: Scope, receive: Receive, send: Send) -> None:
        if settings.os_security_headers:
            host = next((value.decode("latin-1") for name, value in scope.get("headers") or [] if name == b"host"), "")
            send = _with_security_headers(_routed_path(scope), send, host)
        problem = _host_problem(scope)
        if problem:
            await _error(400, problem)(scope, receive, send)
            return
        origins = _origin_list(settings.os_cors_origins)
        await (self._cors_app(origins) if origins else self._checked_http)(scope, receive, send)

    def _cors_app(self, origins: tuple[str, ...]) -> ASGIApp:
        # Outside the auth check: preflights carry no credentials, and errors still get CORS headers.
        if self._cors is None or self._cors[0] != origins:
            cors = CORSMiddleware(
                self._checked_http,
                allow_origins=list(origins),
                allow_credentials="*" not in origins,
                allow_methods=["*"],
                allow_headers=["*"],
            )
            self._cors = (origins, cors)
        return self._cors[1]

    async def _checked_http(self, scope: Scope, receive: Receive, send: Send) -> None:
        conn = HTTPConnection(scope)
        refusal: _Refusal | None = None
        rl_headers: dict[str, str] = {}
        path = _routed_path(scope)
        if _is_cross_site_write(conn):
            refusal = (403, "Cross-site request refused. List the page's origin in OS_CORS_ORIGINS to allow it.", None)
        else:
            refusal = await _account_refusal(conn)
            limiter = get_rate_limiter() if refusal is None and not _is_auth_exempt(path) else None
            if limiter:
                allowed, rl_headers = limiter.check(conn)
                if not allowed:
                    refusal = (429, "Rate limit exceeded. Try again later.", rl_headers)

        # Refuse an oversized body before reading it, and stop reading one that grows past the limit
        # (chunked, or a wrong Content-Length): multipart parsing would otherwise spool it to disk.
        limit, limit_mb = _body_limit(path, conn.headers.get("content-type", ""))
        too_large = f"Request body too large. Max: {limit_mb}MB"
        declared = conn.headers.get("content-length", "")
        if refusal is None and declared.isdigit() and int(declared) > limit:
            refusal = (413, too_large, None)
        if refusal is not None:
            await _error(*refusal)(scope, receive, send)
            return

        received = 0
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise _BodyTooLarge(status_code=413, detail=too_large)
            return message

        async def send_with_rate_headers(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
                headers = MutableHeaders(scope=message)
                for name, value in rl_headers.items():
                    headers[name] = value
            await send(message)

        try:
            await self.app(scope, limited_receive, send_with_rate_headers)
        except _BodyTooLarge:
            if response_started:
                raise
            await _error(413, too_large)(scope, receive, send)
        finally:
            # A change to accounts, sessions or tokens may have ended what an open WebSocket was signed in with.
            if scope["method"] in _STATE_CHANGING_METHODS and path.startswith("/api/auth/"):
                recheck_open_websockets()

    async def _websocket(self, scope: Scope, receive: Receive, send: Send) -> None:
        conn = HTTPConnection(scope)
        refusal: _Refusal | None = None
        problem = _host_problem(scope)
        if problem:
            refusal = (400, problem, None)
        elif not verify_ws_origin(conn) or _session_cookie_from_another_page(conn):
            # Accepted and closed with the reason, before the route runs.
            await _accept_and_close(scope, receive, send, WS_CLOSE_ORIGIN, WS_ORIGIN_REFUSED)
            return
        else:
            exempt = _is_auth_exempt(_routed_path(scope))
            closing, refusal = await _account_ws_refusal(conn, exempt)
            if closing is not None:
                await _accept_and_close(scope, receive, send, *closing)
                return
            if refusal is None:
                limiter = None if exempt else get_rate_limiter()
                if limiter:
                    allowed, rl_headers = limiter.check(conn)
                    if not allowed:
                        refusal = (429, "Rate limit exceeded. Try again later.", rl_headers)
        if refusal is None:
            identity = request_identity(conn)
            if identity is not None and (identity.session_hash is not None or identity.token_id is not None):
                await _serve_while_signed_in(self.app, scope, receive, send, identity)
            else:
                await self.app(scope, receive, send)
        elif "websocket.http.response" in (scope.get("extensions") or {}):
            await _error(*refusal)(scope, receive, send)  # an HTTP response in place of the handshake
        else:
            await send({"type": "websocket.close", "code": 1008, "reason": refusal[1][:120]})


# ---------------------------------------------------------------------------
# Open WebSockets end with the session or token they were opened with
# ---------------------------------------------------------------------------

# How often an open WebSocket asks whether its session or token still stands; a change through /api/auth asks at once.
WS_RECHECK_S = 10.0
_ws_watchers: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
_ws_watchers_lock = threading.Lock()


def recheck_open_websockets() -> None:
    """Have every open WebSocket ask now whether it is still signed in. Callable from any thread."""
    with _ws_watchers_lock:
        watchers = list(_ws_watchers)
    for loop, wake in watchers:
        with contextlib.suppress(RuntimeError):  # its loop has closed
            loop.call_soon_threadsafe(wake.set)


async def _serve_while_signed_in(app: ASGIApp, scope: Scope, receive: Receive, send: Send,
                                 identity: accounts.Identity) -> None:
    """Run a WebSocket route, and close the socket with 4001 once the session or API token it was opened with has
    ended (signed out, revoked, expired), or its account was disabled, deleted or given another role. The route then
    reads a disconnect, as when its client leaves, and nothing more it sends goes out."""
    loop = asyncio.get_running_loop()
    ended: asyncio.Future[None] = loop.create_future()
    wake = asyncio.Event()
    sending = asyncio.Lock()
    closed_by_route = False
    gone: Message = {"type": "websocket.disconnect", "code": WS_CLOSE_KEY, "reason": WS_LOGIN_REFUSED}

    async def guarded_send(message: Message) -> None:
        nonlocal closed_by_route
        async with sending:
            if ended.done():
                return
            if message["type"] == "websocket.close":
                closed_by_route = True
            await send(message)

    async def guarded_receive() -> Message:
        if ended.done():
            return gone
        waiting = asyncio.ensure_future(receive())
        try:
            await asyncio.wait({waiting, ended}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            waiting.cancel()
            raise
        if waiting.done():
            return waiting.result()
        waiting.cancel()
        return gone

    async def watch() -> None:
        while True:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(wake.wait(), WS_RECHECK_S)
            wake.clear()
            try:
                signed_in = await run_in_threadpool(
                    accounts.still_signed_in, accounts.store_for(settings), settings, identity)
            except Exception:  # noqa: BLE001 - auth.db busy or closing: ask again at the next turn
                logger.debug("Could not re-check an open WebSocket's sign-in", exc_info=True)
                continue
            if signed_in:
                continue
            async with sending:
                ended.set_result(None)
                if not closed_by_route:
                    with contextlib.suppress(Exception):  # the socket may already be gone
                        await send({"type": "websocket.close", "code": WS_CLOSE_KEY, "reason": WS_LOGIN_REFUSED})
            logger.info("Closed a WebSocket of %s: its sign-in ended", identity.username)
            return

    entry = (loop, wake)
    with _ws_watchers_lock:
        _ws_watchers.add(entry)
    watcher = asyncio.create_task(watch(), name="ws-sign-in-watch")
    try:
        await app(scope, guarded_receive, guarded_send)
    finally:
        with _ws_watchers_lock:
            _ws_watchers.discard(entry)
        watcher.cancel()


# ---------------------------------------------------------------------------
# Accounts: session cookies, API tokens and route policies
# ---------------------------------------------------------------------------

WS_CLOSE_FORBIDDEN = 4003
WS_PASSWORD_CHANGE = "Change your password first"
WS_ADMIN_ONLY = "Only an admin can do this"
LOGIN_REQUIRED = "Sign in to continue."


def _bearer_header(conn: HTTPConnection) -> str:
    """The Authorization header when its scheme is Bearer, else "": another scheme (a proxy's Basic) is not for this
    server."""
    header = conn.headers.get("authorization", "")
    return header if _bearer_token(header) is not None else ""


def _sends_credential(conn: HTTPConnection) -> bool:
    """The request carries a credential that comes before the cookie: a Bearer header (an API token), or on a
    WebSocket a ?ticket= (an HTTP request takes no ticket)."""
    ticket = conn.scope["type"] == "websocket" and conn.query_params.get("ticket")
    return bool(_bearer_header(conn) or ticket)


def _sends_session_cookie(conn: HTTPConnection) -> bool:
    """The session cookie is the request's credential: it carries one and no other."""
    return bool(accounts.session_token(conn)) and not _sends_credential(conn)


def _request_scheme(conn: HTTPConnection) -> str:
    """http or https as the browser sees this server: the connection's, or X-Forwarded-Proto with OS_TRUST_PROXY."""
    if settings.os_trust_proxy:
        proto = conn.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
        if proto in ("http", "https"):
            return proto
    return "https" if conn.scope.get("scheme") in ("https", "wss") else "http"


def _is_own_origin(origin: str, conn: HTTPConnection) -> bool:
    """``origin`` is this server's own: the same host and port as Host, and the same scheme as the request."""
    return _is_same_origin(origin, conn.headers.get("host")) and origin.lower().startswith(f"{_request_scheme(conn)}://")


def _from_own_page(conn: HTTPConnection) -> bool:
    """Sent by one of this server's own pages: a same-origin Origin, or the browser's Sec-Fetch-Site: same-origin.
    OS_CORS_ORIGINS and OS_WS_ALLOWED_ORIGINS never count: they are for pages that send a key."""
    origin = conn.headers.get("origin")
    if origin:
        return _is_own_origin(origin, conn)
    return conn.headers.get("sec-fetch-site", "").lower() == "same-origin"


def _from_another_page(conn: HTTPConnection) -> bool:
    """Sent by another site's page, as the browser says: Sec-Fetch-Site cross-site or same-site, or a foreign Origin."""
    site = conn.headers.get("sec-fetch-site", "").lower()
    if site in ("cross-site", "same-site"):
        return True
    origin = conn.headers.get("origin")
    return bool(origin) and not _is_own_origin(origin, conn)


def _session_cookie_from_another_page(conn: HTTPConnection) -> bool:
    """A change or a WebSocket sent with the session cookie must prove it comes from this server's own page; a
    browser always sends Origin with both. Without that proof it is refused."""
    return _sends_session_cookie(conn) and not _from_own_page(conn)


def _credential_lockout(conn: HTTPConnection) -> _Refusal | None:
    """The 429 for a wrong token or ticket sent from an address locked out for them. Only a wrong one is held up:
    a session or a valid token is never slowed by another client's guesses from the same address."""
    retry_after = sign_in_limits.retry_after(client_ip(conn), CREDENTIAL, settings.os_auth_failure_limit)
    if retry_after is None:
        return None
    return (429, "Too many failed sign-ins or tokens from this address. Try again later.",
            {"Retry-After": str(retry_after)}, "auth_locked")


def _wrong_credential(conn: HTTPConnection) -> _Refusal | None:
    """A wrong token or ticket: the 429 while its address is locked out, else counted toward that lockout."""
    locked = _credential_lockout(conn)
    if locked is None:
        sign_in_limits.record_failure(client_ip(conn), CREDENTIAL, settings.os_auth_failure_limit)
    return locked


def _account_identity(conn: HTTPConnection) -> tuple[accounts.Identity | None, bool, bool]:
    """(who the request is, whether it sent a token or ticket that is wrong, whether its session cookie was looked
    up and refused). Runs in a worker thread: it reads auth.db."""
    auth_header = _bearer_header(conn)
    if auth_header:
        token = _bearer_token(auth_header)
        identity = accounts.resolve_token(accounts.store_for(settings), token) if token else None
        return identity, identity is None, False
    if conn.scope["type"] == "websocket" and conn.query_params.get("ticket"):
        valid, issued_to = _ws_tickets.take(conn.query_params["ticket"])
        if not valid or issued_to is None:
            return None, True, False
        if issued_to.user_id is None:
            return issued_to, False, False
        identity = accounts.identity_for_user(accounts.store_for(settings), issued_to.user_id, "ticket")
        if identity is not None:
            # The socket lasts as long as the session or token that asked for its ticket.
            identity = replace(identity, session_hash=issued_to.session_hash, token_id=issued_to.token_id)
        return identity, False, False
    token = accounts.session_token(conn)
    # A read sent by another site's page doesn't count as signed in (changes and WebSockets were refused before).
    if token and not _from_another_page(conn):
        identity = accounts.resolve_session(accounts.store_for(settings), settings, token)
        return identity, False, identity is None
    return None, False, False


def _policy_refusal(identity: accounts.Identity | None, policy: str) -> tuple[int, str, str] | None:
    """(HTTP status, message, code) when the route's policy refuses ``identity``."""
    if policy == route_policies.PUBLIC:
        return None
    if identity is None:
        return 401, LOGIN_REQUIRED, "login_required"
    if identity.must_change_password and policy != route_policies.SELF:
        return 403, "Change your password before anything else.", "password_change_required"
    if policy == route_policies.ADMIN and not identity.is_admin:
        return 403, "Only an admin can do this.", "admin_required"
    return None


async def _account_refusal(conn: HTTPConnection) -> _Refusal | None:
    """The refusal of an HTTP request, or None after attaching its identity."""
    scope = conn.scope
    if scope["method"] in _STATE_CHANGING_METHODS and _session_cookie_from_another_page(conn):
        return (403, "Cross-site request refused: a signed-in change must come from this server's own page.", None,
                "cross_site")
    policy = route_policies.route_policy(scope)
    identity, wrong, cookie_refused = await run_in_threadpool(_account_identity, conn)
    # Signing in counts its own failures (src/auth/routes.py); a public route checks no credential.
    if wrong and policy != route_policies.PUBLIC:
        locked = _wrong_credential(conn)
        if locked is not None:
            return locked
    _attach_identity(scope, identity)
    refused = _policy_refusal(identity, policy)
    if refused is None:
        return None
    status, message, code = refused
    headers = None
    if status == 401:
        headers = {"WWW-Authenticate": 'Bearer error="invalid_token"' if wrong else "Bearer"}
        if cookie_refused:
            headers["Set-Cookie"] = accounts.cleared_cookie()
    return status, message, headers, code


async def _account_ws_refusal(conn: HTTPConnection, exempt: bool
                              ) -> tuple[tuple[int, str] | None, _Refusal | None]:
    """((close code, reason), None) of a refused WebSocket, (None, the 429) for a wrong token or ticket from a
    locked-out address, or (None, None) after attaching its identity."""
    identity, wrong, _ = await run_in_threadpool(_account_identity, conn)
    if wrong and not exempt:
        locked = _wrong_credential(conn)
        if locked is not None:
            return None, locked
    _attach_identity(conn.scope, identity)
    refused = _policy_refusal(identity, route_policies.route_policy(conn.scope))
    if refused is None:
        return None, None
    if refused[0] == 401:
        return (WS_CLOSE_KEY, WS_LOGIN_REFUSED), None
    return (WS_CLOSE_FORBIDDEN, WS_PASSWORD_CHANGE if refused[2] == "password_change_required" else WS_ADMIN_ONLY), None
