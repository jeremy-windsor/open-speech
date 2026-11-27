"""Accounts: session cookies, API tokens, CSRF, WebSocket tickets, route policies and the account API.

Each protection has a test that fails when the protection is taken out. These tests sign in for real (real_auth):
no test admin stands in.
"""

from __future__ import annotations

import logging
import re
import time
from types import SimpleNamespace

import pytest
from argon2 import PasswordHasher
from fastapi.testclient import TestClient
from starlette.routing import Mount, WebSocketRoute

from src.auth import core as accounts
from src.auth import passwords, policy
from src.auth import store as auth_store

pytestmark = pytest.mark.real_auth

ORIGIN = {"origin": "https://testserver"}
MEMBER_PASSWORD = "member password one"
ADMIN_PASSWORD = "admin password one"
_LIVE = "wss://testserver/v1/audio/speech/stream"  # wss: the Secure cookie goes along
_REAL_LIVE_ENDPOINT = __import__("src.live_tts.server", fromlist=["live_tts_endpoint"]).live_tts_endpoint


@pytest.fixture
def users(monkeypatch, tmp_path):
    """The real app (no lifespan, no models), with an auth.db of its own and a fast password hash."""
    import src.live_tts.server as live_server
    import src.main as main_module
    from src.config import settings

    for name, value in {
        "os_auth_db_path": str(tmp_path / "auth.db"),
        "os_trust_proxy": False, "os_cors_origins": "", "os_ws_allowed_origins": "", "os_allowed_hosts": "",
        "os_rate_limit": 0, "os_auth_failure_limit": 10, "tts_enabled": True, "tts_live_enabled": True,
        "os_api_docs": False,
    }.items():
        monkeypatch.setattr(settings, name, value)
    monkeypatch.setattr(passwords, "_hasher", PasswordHasher(time_cost=1, memory_cost=8, parallelism=1))
    passwords.dummy_hash.cache_clear()
    opened: list[str] = []

    async def live_session(websocket, **_kwargs):
        from src.middleware import request_identity

        identity = request_identity(websocket)
        opened.append(identity.username if identity else "")
        await websocket.accept()
        await websocket.send_text(f"hello {identity.username if identity else ''}")
        await websocket.close()

    monkeypatch.setattr(live_server, "live_tts_endpoint", live_session)
    app = main_module.create_app()

    def client(**kwargs) -> TestClient:
        kwargs.setdefault("base_url", "https://testserver")
        kwargs.setdefault("headers", dict(ORIGIN))
        return TestClient(app, **kwargs)

    def add_user(name: str, password: str, role: str = "member", must_change: bool = False) -> dict:
        return accounts.store_for(settings).create_user(
            name, passwords.hash_password(password), role, now=time.time(), must_change_password=must_change)

    def sign_in(name: str, password: str, **kwargs) -> TestClient:
        c = client(**kwargs)
        response = c.post("/api/auth/login", json={"username": name, "password": password})
        assert response.status_code == 200, response.text
        return c

    yield SimpleNamespace(app=app, settings=settings, client=client, add_user=add_user, sign_in=sign_in,
                          store=lambda: accounts.store_for(settings), opened=opened, db=tmp_path / "auth.db")
    auth_store.close_all()
    passwords.dummy_hash.cache_clear()


def _set_cookie(response) -> str:
    return next(value for name, value in response.headers.multi_items() if name == "set-cookie")


def _token(c: TestClient) -> str:
    return c.cookies.get(accounts.SESSION_COOKIE)


def _admin(users) -> TestClient:
    users.add_user("boss", ADMIN_PASSWORD, "admin")
    return users.sign_in("boss", ADMIN_PASSWORD)


def _member(users, name: str = "mia") -> TestClient:
    users.add_user(name, MEMBER_PASSWORD)
    return users.sign_in(name, MEMBER_PASSWORD)


# ── Signing in is always required ────────────────────────────────────────────


def test_no_setting_turns_signing_in_off(users, monkeypatch):
    from src.config import Settings

    for name in ("os_api_key", "os_auth_mode", "os_auth_required"):
        assert name not in Settings.model_fields
    monkeypatch.setenv("OS_API_KEY", "secret123")
    monkeypatch.setenv("OS_AUTH_MODE", "none")
    c = users.client()
    assert c.get("/api/history").status_code == 401
    assert c.get("/api/history", headers={"Authorization": "Bearer secret123"}).status_code == 401
    assert c.get("/api/history?api_key=secret123").status_code == 401


def test_a_left_over_api_key_setting_is_reported_once_at_startup(monkeypatch, caplog):
    from src import config

    monkeypatch.setenv("OS_API_KEY", "secret123")
    with caplog.at_level(logging.WARNING):
        config.log_obsolete_warnings(config._check_obsolete_env_vars())
    lines = [record.getMessage() for record in caplog.records if "OS_API_KEY" in record.getMessage()]
    assert len(lines) == 1
    assert "no longer used; sign in and create an API token in Settings › Account" in lines[0]
    assert "secret123" not in caplog.text


# ── Passwords and auth.db ────────────────────────────────────────────────────


def test_passwords_are_argon2id_with_its_default_cost():
    hasher = PasswordHasher()
    assert passwords._hasher.memory_cost == hasher.memory_cost == 65536
    assert passwords._hasher.time_cost == hasher.time_cost
    assert passwords.hash_password("correct horse battery").startswith("$argon2id$")


@pytest.mark.parametrize(("password", "ok"), [
    ("short", False), ("x" * 11, False), ("x" * 129, False), ("aaaaaaaaaaaa", False), ("password1234", False),
    ("PASSWORD1234", False), ("mia-the-user", False), ("a" * 3 + "b" * 9, True), ("twelve chars", True),
    ("x" * 127 + "y", True),
])
def test_new_password_rules(password, ok):
    assert (passwords.check_new_password(password, "mia-the-user") is None) is ok


def test_auth_db_holds_no_plaintext_password_session_or_token(users):
    c = _member(users)
    c.post("/api/auth/password", json={"current": MEMBER_PASSWORD, "new": "a brand new password"})
    token = _token(c)
    assert token
    raw = users.db.read_bytes()
    for secret in (MEMBER_PASSWORD, "a brand new password", token, "admin password"):
        assert secret.encode() not in raw
    assert accounts.token_hash(token).encode() in raw  # what it stores instead


def test_auth_db_is_private_to_the_server_user(users):
    import os
    import stat

    users.store()
    if os.name == "posix":
        assert stat.S_IMODE(users.db.stat().st_mode) == 0o600
    assert users.db.exists()


# ── Signing in ───────────────────────────────────────────────────────────────


def test_wrong_password_and_unknown_user_give_the_same_answer_and_both_hash(users, monkeypatch):
    users.add_user("mia", MEMBER_PASSWORD)
    checked: list[str | None] = []
    real = passwords.verify_password

    def counting(stored_hash, password):
        checked.append(stored_hash)
        return real(stored_hash, password)

    monkeypatch.setattr(passwords, "verify_password", counting)
    c = users.client()
    wrong = c.post("/api/auth/login", json={"username": "mia", "password": "not the password"})
    unknown = c.post("/api/auth/login", json={"username": "nobody", "password": "not the password"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json() == {"error": {"message": "Wrong user name or password.",
                                                        "code": "invalid_credentials"}}
    assert "set-cookie" not in wrong.headers and "set-cookie" not in unknown.headers
    assert len(checked) == 2 and checked[0] and checked[1] is None, "each one runs one hash"


def test_an_unknown_name_runs_a_real_argon2_verify_against_the_dummy_hash(users, monkeypatch):
    verified: list[str] = []

    class Spy:
        def __init__(self, hasher):
            self._hasher = hasher

        def verify(self, stored_hash, password):
            verified.append(stored_hash)
            return self._hasher.verify(stored_hash, password)

        def __getattr__(self, name):
            return getattr(self._hasher, name)

    monkeypatch.setattr(passwords, "_hasher", Spy(passwords._hasher))
    passwords.dummy_hash.cache_clear()
    dummy = passwords.dummy_hash()
    unknown = users.client().post("/api/auth/login", json={"username": "nobody", "password": "not the password"})
    assert unknown.status_code == 401
    assert verified == [dummy] and dummy.startswith("$argon2id$")


def test_a_disabled_account_gets_the_same_answer(users):
    user = users.add_user("mia", MEMBER_PASSWORD)
    users.store().update_user(user["id"], disabled=1)
    refused = users.client().post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD})
    assert refused.status_code == 401 and refused.json()["error"]["code"] == "invalid_credentials"


def test_failures_lock_out_that_name_from_that_address_and_never_a_signed_in_session(users, monkeypatch):
    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 2)
    users.add_user("mia", MEMBER_PASSWORD)
    users.add_user("kim", "kim password here")
    session = users.sign_in("kim", "kim password here")
    c = users.client()
    codes = [c.post("/api/auth/login", json={"username": "mia", "password": "wrong wrong"}).status_code
             for _ in range(2)]
    locked = c.post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD})
    assert codes == [401] * 2
    assert locked.status_code == 429 and locked.json()["error"]["code"] == "auth_locked"
    assert int(locked.headers["Retry-After"]) > 0
    assert c.post("/api/auth/login", json={"username": "kim", "password": "kim password here"}).status_code == 200, \
        "another name from the same address (NAT, Docker Desktop) still signs in"
    elsewhere = users.client(client=("10.9.9.9", 50000))
    assert elsewhere.post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD}).status_code == 200
    assert session.get("/api/auth/sessions").status_code == 200, "a signed-in session is never held up"


def test_a_coarse_cap_per_address_stops_one_address_trying_many_names(users, monkeypatch):
    from src.auth.limits import ADDRESS_FACTOR

    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 2)
    users.add_user("kim", "kim password here")
    session = users.sign_in("kim", "kim password here")
    c = users.client()
    for n in range(2 * ADDRESS_FACTOR):
        assert c.post("/api/auth/login", json={"username": f"guess{n}", "password": "wrong wrong"}).status_code == 401
    locked = c.post("/api/auth/login", json={"username": "kim", "password": "kim password here"})
    assert locked.status_code == 429 and locked.json()["error"]["code"] == "auth_locked"
    assert session.get("/api/auth/sessions").status_code == 200
    assert c.get("/api/auth/me").status_code == 200, "asking who is signed in checks no credential"


def test_parallel_wrong_sign_ins_cant_outrun_the_limits_or_starve_the_server(users, monkeypatch):
    """Sixty wrong passwords sent at once were all hashed, past both limits, and the waiting hashes filled the worker
    threads (/health took seconds). Now one name, and two per address, are checked at a time, and at most two hashes
    run with a short queue: the rest are answered at once."""
    import asyncio
    import threading

    import httpx

    from src.auth.limits import hash_gate

    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 3)
    users.add_user("mia", MEMBER_PASSWORD)
    real = passwords.verify_password
    state = {"active": 0, "most": 0, "calls": 0}
    lock = threading.Lock()

    def slow(stored_hash, password):
        with lock:
            state["calls"] += 1
            state["active"] += 1
            state["most"] = max(state["most"], state["active"])
        time.sleep(0.3)
        try:
            return real(stored_hash, password)
        finally:
            with lock:
                state["active"] -= 1

    monkeypatch.setattr(passwords, "verify_password", slow)

    def client(address):
        transport = httpx.ASGITransport(app=users.app, client=(address, 50000))
        return httpx.AsyncClient(transport=transport, base_url="https://testserver", headers=ORIGIN)

    async def burst():
        async with client("192.168.1.9") as one:
            same = await asyncio.gather(*[one.post("/api/auth/login", json={"username": "mia", "password": f"no {n}"})
                                          for n in range(30)])
        clients = [client(f"10.0.0.{n}") for n in range(1, 13)]
        logins = [c.post("/api/auth/login", json={"username": f"name{n}", "password": "nope nope"})
                  for n, c in enumerate(clients)]

        async def health():
            async with client("10.1.1.1") as h:
                await asyncio.sleep(0.05)
                started = time.monotonic()
                answer = await h.get("/health")
                return answer.status_code, time.monotonic() - started

        *spread, timed = await asyncio.gather(*logins, health())
        for c in clients:
            await c.aclose()
        return same, spread, timed

    same, spread, (health_status, health_s) = asyncio.run(burst())
    same_codes = sorted(r.status_code for r in same)
    assert same_codes.count(401) <= 2, same_codes
    assert all(code in (401, 429) for code in same_codes)
    codes = [r.status_code for r in spread]
    assert codes.count(503) >= 12 - hash_gate.slots - hash_gate.queue, codes
    assert all(r.json()["error"]["code"] == "auth_busy" for r in spread if r.status_code == 503)
    assert state["most"] <= hash_gate.slots, "at most two hashes at once"
    assert health_status == 200 and health_s < 1.0, f"/health took {health_s:.2f} s"


def test_failures_on_one_account_add_a_growing_delay_and_a_success_resets_it(users, monkeypatch):
    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 0)
    now = [1000.0]
    monkeypatch.setattr(accounts, "time", SimpleNamespace(monotonic=lambda: now[0], time=time.time))
    users.add_user("mia", MEMBER_PASSWORD)
    c = users.client()

    def login(name, password="wrong wrong"):
        return c.post("/api/auth/login", json={"username": name, "password": password})

    assert [login("mia").status_code for _ in range(3)] == [401] * 3
    delayed = login("mia", MEMBER_PASSWORD)
    assert delayed.status_code == 429 and delayed.json()["error"]["code"] == "login_delayed"
    assert delayed.headers["Retry-After"] == "1"
    assert login("MIA").status_code == 429, "the name is counted in any case"
    assert login("other").status_code == 401, "only that account waits"
    now[0] += 1.5
    assert login("mia").status_code == 401
    assert login("mia").headers["Retry-After"] == "2", "the delay grows"
    now[0] += 60
    assert login("mia", MEMBER_PASSWORD).status_code == 200
    assert login("mia").status_code == 401, "a success resets the count"
    assert login("mia").status_code == 401
    # The same delay for a name that has no account: no difference shows which names exist.
    for _ in range(3):
        login("ghost")
    assert login("ghost").status_code == 429


def test_guesses_from_another_address_never_keep_an_account_out(users, monkeypatch):
    """One wrong guess each time the delay runs out, from one address, used to keep the real user out: the delay
    grows per address and name, so it holds up only the guesser."""
    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 0)
    now = [1000.0]
    monkeypatch.setattr(accounts, "time", SimpleNamespace(monotonic=lambda: now[0], time=time.time))
    users.add_user("mia", MEMBER_PASSWORD)
    guesser = users.client(client=("192.168.1.66", 50000))
    for _ in range(36):
        assert guesser.post("/api/auth/login", json={"username": "mia", "password": "wrong wrong"}).status_code == 401
        now[0] += 61
    assert guesser.post("/api/auth/login", json={"username": "mia", "password": "wrong wrong"}).status_code == 401
    held = guesser.post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD})
    assert held.status_code == 429 and held.json()["error"]["code"] == "login_delayed", "the guesser waits"
    users.sign_in("mia", MEMBER_PASSWORD, client=("192.168.1.20", 50000))


def test_guesses_for_one_name_from_many_addresses_reach_a_ceiling_that_warns_and_waits_briefly(
        users, monkeypatch, caplog):
    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 0)
    monkeypatch.setattr(accounts, "NAME_CEILING", 5)
    monkeypatch.setattr(accounts, "name_throttle", accounts.LoginThrottle(free=5, max_delay_s=5.0))
    users.add_user("mia", MEMBER_PASSWORD)
    caplog.set_level(logging.WARNING, logger="src.auth.routes")
    for n in range(5):
        c = users.client(client=(f"10.0.0.{n + 1}", 50000))
        assert c.post("/api/auth/login", json={"username": "mia", "password": "wrong wrong"}).status_code == 401
    assert "5 failed sign-ins for 'mia'" in caplog.text
    fresh = users.client(client=("10.0.9.9", 50000))
    waits = fresh.post("/api/auth/login", json={"username": "mia", "password": "wrong wrong"})
    assert waits.status_code == 429 and waits.json()["error"]["code"] == "login_delayed"
    assert 0 < int(waits.headers["Retry-After"]) <= 5
    assert fresh.post("/api/auth/login", json={"username": "other", "password": "wrong wrong"}).status_code == 401


def test_the_delay_never_grows_past_a_minute():
    throttle = accounts.LoginThrottle()
    for _ in range(30):
        throttle.record_failure("x")
    assert 0 < throttle.retry_after("x") <= 60


def test_the_session_cookie_is_httponly_secure_strict_host_prefixed_and_path_root(users):
    users.add_user("mia", MEMBER_PASSWORD)
    response = users.client().post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD})
    cookie = _set_cookie(response)
    name, _, rest = cookie.partition("=")
    attributes = {part.strip().split("=")[0].lower(): part.strip() for part in rest.split(";")[1:]}
    assert name == "__Host-os_session"
    assert "httponly" in attributes and "secure" in attributes
    assert attributes["samesite"].lower() == "samesite=strict"
    assert attributes["path"] == "Path=/"
    assert "domain" not in attributes, "__Host- forbids a Domain"
    assert response.headers["cache-control"] == "no-store"


def test_a_session_is_not_issued_over_plain_http_except_to_localhost(users, monkeypatch):
    users.add_user("mia", MEMBER_PASSWORD)
    body = {"username": "mia", "password": MEMBER_PASSWORD}
    plain = users.client(base_url="http://lan-box", headers={"origin": "http://lan-box"})
    refused = plain.post("/api/auth/login", json=body)
    assert refused.status_code == 403 and refused.json()["error"]["code"] == "https_required"
    for host in ("localhost", "127.0.0.1", "app.localhost"):
        local = users.client(base_url=f"http://{host}", headers={"origin": f"http://{host}"})
        assert local.post("/api/auth/login", json=body).status_code == 200
    forwarded = {"origin": "http://lan-box", "x-forwarded-proto": "https"}
    assert plain.post("/api/auth/login", json=body, headers=forwarded).status_code == 403, "untrusted proxy"
    monkeypatch.setattr(users.settings, "os_trust_proxy", True)
    assert plain.post("/api/auth/login", json=body, headers=forwarded).status_code == 200


@pytest.mark.parametrize(("host", "secure"), [
    ("[::1]:8100", True), ("127.0.0.1:8100", True), ("localhost", True), ("lan-box:8100", False),
    ("192.168.1.5", False), ("[fd00::1]", False),
])
def test_plain_http_counts_as_secure_only_for_a_localhost_address(host, secure):
    from src.config import Settings

    conn = SimpleNamespace(scope={"scheme": "http"}, headers={"host": host})
    assert accounts.is_secure_transport(conn, Settings(_env_file=None)) is secure


def test_the_session_id_changes_at_login_and_ends_at_logout_and_password_change(users):
    users.add_user("mia", MEMBER_PASSWORD)
    c = users.sign_in("mia", MEMBER_PASSWORD)
    first = _token(c)
    c.post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD})
    second = _token(c)
    assert first != second
    stale = users.client(cookies={accounts.SESSION_COOKIE: first})
    assert stale.get("/api/auth/sessions").status_code == 401, "signing in again ends the session it replaced"

    other = users.sign_in("mia", MEMBER_PASSWORD)
    changed = c.post("/api/auth/password", json={"current": MEMBER_PASSWORD, "new": "another good password"})
    assert changed.status_code == 200
    assert other.get("/api/auth/sessions").status_code == 401, "a password change ends the other sessions"
    assert c.get("/api/auth/sessions").status_code == 200, "and keeps this one"

    kept = _token(c)
    assert c.post("/api/auth/logout").status_code == 204
    assert users.client(cookies={accounts.SESSION_COOKIE: kept}).get("/api/auth/sessions").status_code == 401


@pytest.mark.parametrize("how", ["expired", "idle", "deleted", "disabled"])
def test_an_ended_session_gets_401_on_http_and_on_a_websocket(users, how):
    user = users.add_user("mia", MEMBER_PASSWORD)
    c = users.sign_in("mia", MEMBER_PASSWORD)
    with c.websocket_connect(_LIVE) as ws:
        assert ws.receive_text() == "hello mia"
    token = _token(c)
    id_hash = accounts.token_hash(token)
    store = users.store()
    if how == "expired":
        store._run("UPDATE sessions SET expires_at = ? WHERE id_hash = ?", (time.time() - 1, id_hash))
    elif how == "idle":
        store._run("UPDATE sessions SET last_seen_at = ? WHERE id_hash = ?", (time.time() - 31 * 86400, id_hash))
    elif how == "deleted":
        store.delete_session(id_hash)
    else:
        store.update_user(user["id"], disabled=1)
    refused = users.client(cookies={accounts.SESSION_COOKIE: token}).get("/api/history")
    assert refused.status_code == 401 and refused.json()["error"]["code"] == "login_required"
    assert "Max-Age=0" in refused.headers["set-cookie"], "the stale cookie is cleared"
    with users.client(cookies={accounts.SESSION_COOKIE: token}).websocket_connect(_LIVE) as ws:
        assert ws.receive() == {"type": "websocket.close", "code": 4001, "reason": "Sign in to continue"}
    assert users.opened == ["mia"]


def test_anonymous_requests_get_401_except_the_public_paths(users):
    c = users.client()
    assert c.get("/api/auth/me").json() == {"user": None}
    refused = c.get("/api/history")
    assert refused.status_code == 401
    assert refused.json() == {"error": {"message": "Sign in to continue.", "code": "login_required"}}
    assert c.get("/api/does-not-exist").status_code == 401, "a 404 is for a signed-in caller"
    for path in ("/health", "/web", "/favicon.ico"):
        assert c.get(path).status_code == 200, path
    assert c.get("/static/css/tokens.css").status_code in (200, 404)
    assert c.get("/v1/reader/media/x.mp3").status_code != 401, "signed links check their own signature"
    with c.websocket_connect(_LIVE) as ws:
        assert ws.receive() == {"type": "websocket.close", "code": 4001, "reason": "Sign in to continue"}


def test_a_wrong_bearer_on_a_public_route_guesses_nothing(users, monkeypatch):
    """A script with a revoked token asks /api/auth/me with it: that never counts toward the lockout."""
    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 2)
    c = users.client()
    for _ in range(3):
        assert c.get("/api/auth/me", headers={"Authorization": "Bearer os_revoked"}).json()["user"] is None
    users.add_user("mia", MEMBER_PASSWORD)
    assert c.post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD}).status_code == 200


# ── The first admin ──────────────────────────────────────────────────────────


def test_the_first_start_creates_admin_admin_that_must_change_its_password(users, caplog):
    with caplog.at_level(logging.WARNING):
        rows = users.store().list_users()
    assert [(row["username"], row["role"], row["must_change_password"], row["default_password"]) for row in rows] \
        == [("admin", "admin", 1, 1)]
    assert "admin" in caplog.text and "default password" in caplog.text
    assert accounts.ensure_first_admin(users.store()) is False, "only when no account exists"


@pytest.mark.parametrize("address", ["127.0.0.1", "::1", "192.168.1.20", "10.4.5.6", "172.20.0.4", "169.254.3.4",
                                     "fd12:3456::1", "fe80::1", "::ffff:192.168.1.20"])
def test_the_default_password_works_from_loopback_and_the_lan(users, address):
    c = users.client(client=(address, 50000))
    response = c.post("/api/auth/login", json={"username": "admin", "password": "admin"})
    assert response.status_code == 200 and response.json()["must_change_password"] is True


def _default_refused(users, caplog, response) -> None:
    wrong = users.client().post("/api/auth/login", json={"username": "admin", "password": "wrong wrong"})
    assert response.status_code == 401
    assert response.json() == wrong.json(), "the same answer as a wrong password"
    assert "set-cookie" not in response.headers
    assert "default password" in caplog.text


@pytest.mark.parametrize("address", ["203.0.113.9", "8.8.8.8", "100.64.0.1", "2001:db8::1", "testclient"])
def test_the_default_password_is_refused_from_a_public_address(users, caplog, address):
    with caplog.at_level(logging.WARNING):
        response = users.client(client=(address, 50000)).post(
            "/api/auth/login", json={"username": "admin", "password": "admin"})
    _default_refused(users, caplog, response)


@pytest.mark.parametrize("header", [
    {"x-forwarded-for": "192.168.1.20"}, {"forwarded": "for=192.168.1.20"}, {"x-real-ip": "127.0.0.1"},
    {"x-forwarded-proto": "https"}, {"cf-connecting-ip": "10.0.0.1"}, {"x-forwarded-host": "speech.example.com"},
    {"true-client-ip": "192.168.1.20"}, {"x-client-ip": "192.168.1.20"},
])
def test_the_default_password_is_refused_through_a_proxy(users, caplog, header):
    with caplog.at_level(logging.WARNING):
        response = users.client(client=("127.0.0.1", 50000)).post(
            "/api/auth/login", json={"username": "admin", "password": "admin"}, headers=header)
    _default_refused(users, caplog, response)


def test_the_default_password_is_refused_with_trust_proxy_on(users, caplog, monkeypatch):
    monkeypatch.setattr(users.settings, "os_trust_proxy", True)
    with caplog.at_level(logging.WARNING):
        response = users.client(client=("127.0.0.1", 50000)).post(
            "/api/auth/login", json={"username": "admin", "password": "admin"})
    _default_refused(users, caplog, response)


@pytest.mark.parametrize("host", ["lan-box", "lan-box.local", "192.168.1.5:8100", "localhost:8100", "[fd00::5]"])
def test_the_default_password_works_by_an_ip_address_or_a_local_name(users, monkeypatch, host):
    c = users.client(client=("192.168.1.20", 50000))
    response = c.post("/api/auth/login", json={"username": "admin", "password": "admin"},
            headers={"host": host, "origin": f"https://{host}"})
    assert response.status_code == 200, response.text


@pytest.mark.parametrize("host", ["speech.example.com", "box.lan", "speech.example.com:8100"])
def test_the_default_password_is_refused_for_a_public_name(users, caplog, monkeypatch, host):
    """A router's port forward or a proxy that adds no header looks like the LAN; the name it was asked by doesn't."""
    monkeypatch.setattr(users.settings, "os_allowed_hosts", "*")
    with caplog.at_level(logging.WARNING):
        response = users.client(client=("192.168.1.20", 50000)).post(
            "/api/auth/login", json={"username": "admin", "password": "admin"},
            headers={"host": host, "origin": f"https://{host}"})
    _default_refused(users, caplog, response)


def test_the_default_password_ends_24_hours_after_the_first_start(users, caplog):
    users.store()._run("UPDATE users SET created_at = ? WHERE username = 'admin'", (time.time() - 25 * 3600,))
    with caplog.at_level(logging.WARNING):
        response = users.client(client=("127.0.0.1", 50000)).post(
            "/api/auth/login", json={"username": "admin", "password": "admin"})
    _default_refused(users, caplog, response)
    assert "docker compose exec -u openspeech open-speech python -m src.auth reset-password admin" in caplog.text
    users.store()._run("UPDATE users SET created_at = ? WHERE username = 'admin'", (time.time() - 23 * 3600,))
    assert users.client(client=("127.0.0.1", 50000)).post(
        "/api/auth/login", json={"username": "admin", "password": "admin"}).status_code == 200


def test_a_changed_admin_password_works_from_anywhere(users):
    c = users.sign_in("admin", "admin", client=("127.0.0.1", 50000))
    assert c.post("/api/auth/password", json={"current": "admin", "new": "now a real password"}).status_code == 200
    remote = users.client(client=("203.0.113.9", 50000), headers={**ORIGIN, "x-forwarded-for": "203.0.113.9"})
    assert remote.post("/api/auth/login", json={"username": "admin", "password": "now a real password"}).status_code \
        == 200


def test_until_the_password_is_changed_only_the_account_routes_work(users):
    c = users.sign_in("admin", "admin", client=("127.0.0.1", 50000))
    for method, path in [("GET", "/api/history"), ("GET", "/api/auth/users"), ("POST", "/api/auth/ws-ticket"),
                         ("GET", "/api/auth/sessions"), ("GET", "/v1/models")]:
        refused = c.request(method, path)
        assert refused.status_code == 403, path
        assert refused.json()["error"]["code"] == "password_change_required"
    with c.websocket_connect(_LIVE) as ws:
        assert ws.receive() == {"type": "websocket.close", "code": 4003, "reason": "Change your password first"}
    assert c.get("/api/auth/me").json()["must_change_password"] is True
    weak = c.post("/api/auth/password", json={"current": "admin", "new": "admin"})
    assert weak.status_code == 422 and weak.json()["error"]["code"] == "weak_password"
    assert c.post("/api/auth/password", json={"current": "admin", "new": "now a real password"}).status_code == 200
    assert c.get("/api/auth/users").status_code == 200
    assert c.post("/api/auth/logout").status_code == 204


def test_an_admin_reset_forces_a_change_at_the_next_sign_in(users):
    admin = _admin(users)
    mia = users.add_user("mia", MEMBER_PASSWORD)
    old = users.sign_in("mia", MEMBER_PASSWORD)
    assert admin.patch(f"/api/auth/users/{mia['id']}", json={"password": "a temporary password"}).status_code == 200
    assert old.get("/api/auth/sessions").status_code == 401, "a reset ends the user's sessions"
    c = users.sign_in("mia", "a temporary password")
    assert c.get("/api/history").json()["error"]["code"] == "password_change_required"


# ── CSRF and WebSockets ──────────────────────────────────────────────────────


@pytest.mark.parametrize("cors", ["", "*", "https://evil.example"])
@pytest.mark.parametrize("headers", [{"origin": "https://evil.example"}, {}, {"sec-fetch-site": "cross-site"},
                                     {"origin": "null"}], ids=["foreign-origin", "no-origin", "cross-site", "null"])
def test_a_cookie_write_from_another_page_or_none_is_refused(users, monkeypatch, cors, headers):
    c = _member(users)
    monkeypatch.setattr(users.settings, "os_cors_origins", cors)
    c.headers.pop("origin", None)
    refused = c.post("/api/auth/ws-ticket", headers=headers)
    assert refused.status_code == 403
    assert c.post("/api/auth/ws-ticket", headers={"sec-fetch-site": "same-origin"}).status_code == 200
    assert c.post("/api/auth/ws-ticket", headers=ORIGIN).status_code == 200


def test_a_ticket_in_the_query_never_excuses_a_cookie_write_from_another_page(users):
    c = _member(users)
    c.headers.pop("origin", None)
    refused = c.post("/api/auth/ws-ticket?ticket=x", headers={"origin": "https://evil.example"})
    assert refused.status_code == 403
    assert c.post("/api/auth/ws-ticket?ticket=x").status_code == 403, "nor a write with no Origin"


def test_an_origin_with_another_scheme_is_another_page(users, monkeypatch):
    c = _member(users)
    c.headers.pop("origin", None)
    assert c.post("/api/auth/ws-ticket", headers={"origin": "http://testserver"}).status_code == 403
    assert c.get("/api/auth/sessions", headers={"origin": "http://testserver"}).status_code == 401
    # Behind a TLS proxy the browser's scheme is X-Forwarded-Proto's, with OS_TRUST_PROXY on.
    monkeypatch.setattr(users.settings, "os_trust_proxy", True)
    proxied = {"origin": "http://testserver", "x-forwarded-proto": "http"}
    assert c.post("/api/auth/ws-ticket", headers=proxied).status_code == 200


def test_a_wrong_bearer_never_clears_a_good_session_cookie(users):
    c = _member(users)
    refused = c.get("/api/auth/sessions", headers={"Authorization": "Bearer guess"})
    assert refused.status_code == 401
    assert "set-cookie" not in refused.headers
    assert c.get("/api/auth/sessions").status_code == 200


def test_an_authorization_header_that_isnt_bearer_is_no_credential(users, monkeypatch):
    """A reverse proxy's Basic credentials ride along on every request: the session cookie still signs the browser
    in, under the cookie's own rules, and nothing counts toward the lockout."""
    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 2)
    basic = {"Authorization": "Basic dXNlcjpwYXNz"}
    c = _member(users)
    for _ in range(4):
        assert c.get("/api/auth/sessions", headers=basic).status_code == 200
    assert c.post("/api/auth/ws-ticket", headers=basic).status_code == 200
    assert c.post("/api/auth/ws-ticket", headers={**basic, "origin": "https://evil.example"}).status_code == 403
    with c.websocket_connect(_LIVE, headers=basic) as ws:
        assert ws.receive_text() == "hello mia"
    anonymous = users.client()
    for _ in range(4):
        refused = anonymous.get("/api/auth/sessions", headers=basic)
        assert refused.status_code == 401 and refused.headers["www-authenticate"] == "Bearer"
    assert anonymous.get("/api/auth/sessions", headers={"Authorization": "Bearer guess"}).status_code == 401


def test_a_cookie_read_from_another_page_is_not_signed_in(users):
    c = _member(users)
    c.headers.pop("origin", None)
    assert c.get("/api/auth/sessions").status_code == 200, "a same-origin read needs no Origin"
    assert c.get("/api/auth/sessions", headers={"origin": "https://evil.example"}).status_code == 401
    assert c.get("/api/auth/sessions", headers={"sec-fetch-site": "same-site"}).status_code == 401


def test_a_bearer_write_is_not_held_to_the_cookie_rule(users):
    token = _token_for(users, "mia")
    c = users.client(headers={})
    assert c.post("/api/auth/ws-ticket", headers={"Authorization": f"Bearer {token}"}).status_code == 200


@pytest.mark.parametrize("allowed", ["", "*", "https://evil.example"])
@pytest.mark.parametrize("origin", ["https://evil.example", None])
def test_a_websocket_with_a_cookie_and_a_foreign_origin_is_refused(users, monkeypatch, allowed, origin):
    c = _member(users)
    monkeypatch.setattr(users.settings, "os_ws_allowed_origins", allowed)
    c.headers.pop("origin", None)
    with c.websocket_connect(_LIVE, headers={"origin": origin} if origin else {}) as ws:
        closed = ws.receive()
    assert closed["type"] == "websocket.close" and closed["code"] == 1008
    with c.websocket_connect(_LIVE, headers=ORIGIN) as ws:
        assert ws.receive_text() == "hello mia"
    assert users.opened == ["mia"]


def test_a_ticket_issued_to_a_user_works_once_and_carries_that_user(users):
    ann_ticket = _member(users, "ann").post("/api/auth/ws-ticket").json()["ticket"]
    anonymous = users.client()
    with anonymous.websocket_connect(f"{_LIVE}?ticket={ann_ticket}") as ws:
        assert ws.receive_text() == "hello ann"
    with anonymous.websocket_connect(f"{_LIVE}?ticket={ann_ticket}") as ws:
        assert ws.receive() == {"type": "websocket.close", "code": 4001, "reason": "Sign in to continue"}
    assert users.opened == ["ann"]


def test_one_users_tickets_never_push_out_anothers(users):
    from src.middleware import WS_TICKETS_PER_USER

    ann = _member(users, "ann")
    bob = _member(users, "bob")
    bob_ticket = bob.post("/api/auth/ws-ticket").json()["ticket"]
    ann_tickets = [ann.post("/api/auth/ws-ticket").json()["ticket"] for _ in range(WS_TICKETS_PER_USER + 5)]
    with users.client().websocket_connect(f"{_LIVE}?ticket={bob_ticket}") as ws:
        assert ws.receive_text() == "hello bob"
    with users.client().websocket_connect(f"{_LIVE}?ticket={ann_tickets[0]}") as ws:
        assert ws.receive()["code"] == 4001, "ann's own oldest made room"
    with users.client().websocket_connect(f"{_LIVE}?ticket={ann_tickets[-1]}") as ws:
        assert ws.receive_text() == "hello ann"


def test_a_ticket_of_a_user_disabled_since_is_refused(users):
    mia = users.add_user("mia", MEMBER_PASSWORD)
    ticket = users.sign_in("mia", MEMBER_PASSWORD).post("/api/auth/ws-ticket").json()["ticket"]
    users.store().update_user(mia["id"], disabled=1)
    with users.client().websocket_connect(f"{_LIVE}?ticket={ticket}") as ws:
        assert ws.receive()["code"] == 4001


# ── Route policies ───────────────────────────────────────────────────────────


def _all_routes(monkeypatch):
    import src.main as main_module
    from src.config import settings

    monkeypatch.setattr(settings, "os_api_docs", True)
    monkeypatch.setattr(settings, "reader_enabled", True)
    return main_module.create_app().routes


def _declared(route) -> list[tuple[str, str]]:
    if isinstance(route, WebSocketRoute) or type(route).__name__ == "APIWebSocketRoute":
        return [("WS", route.path)]
    return [(method, route.path) for method in sorted(route.methods - {"HEAD"} or route.methods)]


def test_every_registered_route_declares_its_policy(monkeypatch):
    missing, seen = [], set()
    for route in _all_routes(monkeypatch):
        if isinstance(route, Mount):
            assert route.path in policy.PUBLIC_MOUNTS, route.path
            continue
        for method, path in _declared(route):
            seen.add((method, path))
            if policy.declared_policy(method, path) is None:
                missing.append(f"{method} {path}")
    assert not missing, "routes without a policy in src/auth/policy.py: " + ", ".join(missing)
    stale = [f"{m} {p}" for m, p in policy.ROUTE_POLICIES if (m, p) not in seen and m != "HEAD"]
    assert not stale, "policies for routes that don't exist: " + ", ".join(stale)


def test_a_route_without_a_policy_is_admin_only(users):
    @users.app.get("/api/unlisted")
    async def unlisted():
        return {"ok": True}

    member = _member(users)
    assert member.get("/api/unlisted").json()["error"]["code"] == "admin_required"
    assert _admin(users).get("/api/unlisted").status_code == 200


def test_only_admins_define_ai_connections_and_every_account_picks_one():
    rules = policy.ROUTE_POLICIES
    for route in [("PUT", "/api/assistant/connection"), ("DELETE", "/api/assistant/connection"),
                  ("POST", "/api/assistant/connection/check"), ("POST", "/api/assistant/assistants"),
                  ("PUT", "/api/assistant/assistants/{assistant_id}"),
                  ("DELETE", "/api/assistant/assistants/{assistant_id}"),
                  ("POST", "/api/assistant/assistants/{assistant_id}/check")]:
        assert rules[route] == policy.ADMIN, route
    assert rules[("POST", "/api/assistant/assistants/{assistant_id}/activate")] == policy.MEMBER
    assert rules[("GET", "/api/assistant/assistants")] == rules[("GET", "/api/assistant/connection")] == policy.MEMBER


def test_the_admin_endpoints_of_the_design_are_admin_only():
    admin = {(m, p) for (m, p), rule in policy.ROUTE_POLICIES.items() if rule == policy.ADMIN}
    for route in [
        ("POST", "/api/models/{model_id:path}/load"), ("POST", "/api/models/{model_id:path}/download"),
        ("POST", "/api/models/{model_id:path}/prefetch"), ("DELETE", "/api/models/{model_id:path}"),
        ("DELETE", "/api/models/{model_id:path}/artifacts"), ("POST", "/api/ps/{model:path}"),
        ("DELETE", "/api/ps/{model:path}"), ("POST", "/api/pull/{model:path}"), ("POST", "/v1/audio/models/load"),
        ("POST", "/v1/audio/models/unload"), ("PUT", "/api/assistant/connection"),
        ("DELETE", "/api/assistant/connection"), ("POST", "/api/assistant/connection/check"),
        ("POST", "/api/assistant/assistants"), ("PUT", "/api/assistant/assistants/{assistant_id}"),
        ("DELETE", "/api/assistant/assistants/{assistant_id}"),
        ("POST", "/api/assistant/assistants/{assistant_id}/check"), ("POST", "/api/assistant/presets"),
        ("PUT", "/api/assistant/presets/{preset_id}"), ("DELETE", "/api/assistant/presets/{preset_id}"),
        ("GET", "/api/auth/users"), ("POST", "/api/auth/users"), ("PATCH", "/api/auth/users/{user_id}"),
        ("DELETE", "/api/auth/users/{user_id}"),
    ]:
        assert route in admin, route


def test_a_member_gets_403_on_every_admin_route(users):
    member = _member(users)
    admin_routes = [(m, p) for (m, p), rule in policy.ROUTE_POLICIES.items() if rule == policy.ADMIN]
    assert len(admin_routes) > 20
    for method, path in admin_routes:
        concrete = re.sub(r"\{[^}]+\}", "1", path)
        refused = member.request(method, concrete, json={})
        assert refused.status_code == 403, f"{method} {concrete}: {refused.status_code}"
        assert refused.json()["error"]["code"] == "admin_required"


def test_members_see_only_the_host_and_model_of_the_ai_connection(users, monkeypatch):
    monkeypatch.setattr(users.settings, "os_assistant_url", "http://ai-server.lan:8080/v1")
    monkeypatch.setattr(users.settings, "os_assistant_model", "qwen")
    monkeypatch.setattr(users.settings, "os_assistant_extra_body", '{"top_k": 20}')
    member = _member(users)
    view = member.get("/api/assistant/connection").json()
    assert view == {"enabled": True, "locked": False, "host": "ai-server.lan:8080", "model": "qwen"}
    listed = member.get("/api/assistant/assistants").json()
    assert listed["env"] == view, "of the server's own connection, its host and model"
    assert listed["assistants"] == []
    full = _admin(users).get("/api/assistant/connection").json()
    assert full["url"] == "http://ai-server.lan:8080/v1" and full["extra_body"] == {"top_k": 20}


# ── The account API ──────────────────────────────────────────────────────────


def test_a_user_name_taken_while_the_password_is_hashed_is_a_409(users, monkeypatch):
    admin = _admin(users)
    store = users.store()
    real_find = store.find_user

    def find_then_lose_the_race(name):
        if name == "mia" and real_find(name) is None:
            users.add_user("mia", MEMBER_PASSWORD)  # the other request's insert lands after this one's check
            return None
        return real_find(name)

    monkeypatch.setattr(store, "find_user", find_then_lose_the_race)
    late = admin.post("/api/auth/users", json={"username": "mia", "password": MEMBER_PASSWORD})
    assert late.status_code == 409 and late.json()["error"]["code"] == "username_taken"
    assert not store._conn.in_transaction
    assert admin.post("/api/auth/users", json={"username": "kim", "password": MEMBER_PASSWORD}).status_code == 201


def test_an_admin_manages_users_and_the_last_admin_stays(users):
    admin = _admin(users)
    created = admin.post("/api/auth/users", json={"username": "mia", "password": MEMBER_PASSWORD})
    assert created.status_code == 201 and created.json()["role"] == "member"
    assert created.json()["must_change_password"] is True
    assert admin.post("/api/auth/users", json={"username": "MIA", "password": MEMBER_PASSWORD}).status_code == 409
    weak = admin.post("/api/auth/users", json={"username": "kim", "password": "short"})
    assert weak.status_code == 422 and weak.json()["error"]["param"] == "password"
    bad = admin.post("/api/auth/users", json={"username": "no spaces", "password": MEMBER_PASSWORD})
    assert bad.status_code == 422 and bad.json()["error"]["param"] == "username"
    names = [user["username"] for user in admin.get("/api/auth/users").json()["users"]]
    assert names == ["admin", "boss", "mia"]
    first = users.store().find_user("admin")
    assert admin.delete(f"/api/auth/users/{first['id']}").status_code == 204
    boss = users.store().find_user("boss")
    assert admin.patch(f"/api/auth/users/{boss['id']}", json={"role": "member"}).json()["error"]["code"] \
        == "last_admin"
    assert admin.patch(f"/api/auth/users/{boss['id']}", json={"disabled": True}).status_code == 409
    assert admin.delete(f"/api/auth/users/{boss['id']}").json()["error"]["code"] == "own_account"
    mia = users.store().find_user("mia")
    assert admin.patch(f"/api/auth/users/{mia['id']}", json={"role": "admin"}).json()["role"] == "admin"
    assert admin.patch(f"/api/auth/users/{boss['id']}", json={"role": "member"}).status_code == 200
    assert admin.get("/api/auth/users").json()["error"]["code"] == "admin_required", "the role applies at once"
    assert admin.delete("/api/auth/users/999").status_code == 403


def test_disabling_a_user_ends_its_sessions(users):
    admin = _admin(users)
    mia = users.add_user("mia", MEMBER_PASSWORD)
    c = users.sign_in("mia", MEMBER_PASSWORD)
    assert admin.patch(f"/api/auth/users/{mia['id']}", json={"disabled": True}).json()["disabled"] is True
    assert c.get("/api/auth/sessions").status_code == 401
    assert not users.store().list_sessions(mia["id"])


def test_sensitive_actions_ask_for_the_password_after_15_minutes(users):
    admin = _admin(users)
    users.store()._run("UPDATE sessions SET authenticated_at = ?", (time.time() - 16 * 60,))
    assert admin.get("/api/auth/me").json()["reauth_required"] is True
    asked = admin.post("/api/auth/users", json={"username": "mia", "password": MEMBER_PASSWORD})
    assert asked.status_code == 403 and asked.json()["error"]["code"] == "reauth_required"
    assert admin.get("/api/auth/users").status_code == 200, "reading needs no password"
    assert admin.post("/api/auth/reauth", json={"password": "wrong wrong"}).json()["error"]["code"] == "wrong_password"
    assert admin.post("/api/auth/reauth", json={"password": ADMIN_PASSWORD}).json() == {"ok": True}
    assert admin.post("/api/auth/users", json={"username": "mia", "password": MEMBER_PASSWORD}).status_code == 201


def test_a_wrong_current_password_counts_toward_the_delay(users, monkeypatch):
    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 0)
    c = _member(users)
    codes = [c.post("/api/auth/password", json={"current": "wrong wrong", "new": "another good password"})
             .status_code for _ in range(4)]
    assert codes == [403, 403, 403, 429]


def test_sessions_list_and_sign_out_everywhere_else(users):
    users.add_user("mia", MEMBER_PASSWORD)
    phone = users.sign_in("mia", MEMBER_PASSWORD, headers={**ORIGIN, "user-agent": "Phone"})
    laptop = users.sign_in("mia", MEMBER_PASSWORD, headers={**ORIGIN, "user-agent": "Laptop"})
    sessions = laptop.get("/api/auth/sessions").json()["sessions"]
    assert {(s["user_agent"], s["current"]) for s in sessions} == {("Phone", False), ("Laptop", True)}
    assert all(set(s) == {"id", "created_at", "last_seen_at", "expires_at", "user_agent", "ip", "current"}
               for s in sessions)
    _member(users, "kim").delete(f"/api/auth/sessions/{sessions[0]['id']}")
    assert phone.get("/api/auth/sessions").status_code == 200, "another user can't end it"
    assert laptop.delete("/api/auth/sessions").json() == {"ended": 1}
    assert phone.get("/api/auth/sessions").status_code == 401
    current = next(s for s in sessions if s["current"])
    ended = laptop.delete(f"/api/auth/sessions/{current['id']}")
    assert ended.status_code == 204 and "Max-Age=0" in ended.headers["set-cookie"]
    assert laptop.delete("/api/auth/sessions/nope").status_code == 401


def test_the_sign_in_log_records_successes_and_failures(users):
    users.add_user("mia", MEMBER_PASSWORD)
    c = users.client()
    c.post("/api/auth/login", json={"username": "mia", "password": "wrong wrong"})
    c.post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD})
    c.post("/api/auth/logout")
    assert [event["event"] for event in users.store().events()] == ["logout", "login", "login_failed"]


# ── The command line ─────────────────────────────────────────────────────────


def test_the_cli_creates_an_admin_and_resets_a_password_asking_for_it(users, monkeypatch, capsys):
    from src.auth import __main__ as cli

    monkeypatch.setattr(cli, "settings", users.settings)
    answers = iter(["cli admin password", "cli admin password"])
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt="": next(answers))
    assert cli.main(["create-admin", "--username", "root"]) == 0
    root = users.store().find_user("root")
    assert root["role"] == "admin" and not root["must_change_password"]
    assert cli.main(["create-admin", "--username", "root"]) == 1, "an existing name is refused"
    session = users.sign_in("root", "cli admin password")
    token = session.post("/api/auth/tokens", json={"name": "script"}).json()["token"]
    answers = iter(["short", "a fresh cli password", "a fresh cli password"])
    assert cli.main(["reset-password", "root"]) == 0
    assert session.get("/api/auth/sessions").status_code == 401, "a reset signs it out everywhere"
    by_token = users.client(headers={}).get("/api/auth/sessions", headers=_bearer(token))
    assert by_token.status_code == 401, "and revokes its API tokens"
    said = capsys.readouterr()
    assert "needs at least 12" in said.err
    assert "revoked 1 API token." in said.out
    assert users.sign_in("root", "a fresh cli password")
    with pytest.raises(SystemExit):
        cli.main(["reset-password", "root", "--password", "x"])


# ── Models a member may use ──────────────────────────────────────────────────


def test_a_member_uses_only_models_already_here_for_transcription(users):
    """A registry model a member names would be downloaded and loaded for it: an admin's job."""
    from src.services.stt import ModelNotAvailableError, check_stt_model_offered

    class Router:
        def loaded_models(self):
            return []

        def list_cached_models(self):
            return [{"model": "Systran/faster-whisper-small"}]

    member = accounts.Identity(user_id=2, username="mia", role="member", via="session")
    admin = accounts.Identity(user_id=1, username="boss", role="admin", via="session")
    settings = SimpleNamespace(stt_model="Systran/faster-whisper-base", stt_translate_model="")
    token = accounts.current_identity.set(member)
    try:
        for ok in ("Systran/faster-whisper-base", "Systran/faster-whisper-small"):
            check_stt_model_offered(ok, Router(), settings)
        with pytest.raises(ModelNotAvailableError, match="Ask an admin"):
            check_stt_model_offered("Systran/faster-whisper-medium", Router(), settings)
        accounts.current_identity.set(admin)
        check_stt_model_offered("Systran/faster-whisper-medium", Router(), settings)
    finally:
        accounts.current_identity.reset(token)
    check_stt_model_offered("Systran/faster-whisper-medium", Router(), settings)  # no account: as before


def test_a_member_gets_403_for_a_model_that_isnt_here_on_every_path(users):
    member = _member(users)
    wav = {"file": ("a.wav", b"RIFF0000WAVE", "audio/wav")}
    stt = member.post("/v1/audio/transcriptions", data={"model": "Systran/faster-whisper-medium"}, files=wav)
    assert stt.status_code == 403 and stt.json()["error"]["code"] == "model_not_available"
    tts = member.post("/v1/audio/speech", json={"model": "pocket-tts", "input": "Hello.", "voice": "alba"})
    assert tts.status_code == 403 and tts.json()["error"]["code"] == "model_not_available"
    reader = member.post("/v1/reader/documents/nope/render", json={"from_block": 0, "model": "pocket-tts", "voice": "alba"})
    assert reader.status_code == 403 and reader.json()["error"]["code"] == "model_not_available"
    with member.websocket_connect("wss://testserver/v1/audio/stream?model=Systran/faster-whisper-medium") as ws:
        closed = ws.receive()
    assert closed["code"] == 1008 and closed["reason"] == "Model not available: ask an admin"
    admin = _admin(users)
    as_admin = admin.post("/v1/audio/speech", json={"model": "pocket-tts", "input": "Hello.", "voice": "alba"})
    assert as_admin.status_code != 403, "an admin may load what it likes"


def test_a_member_speaks_on_the_live_reader_only_with_a_model_that_is_here(users, monkeypatch):
    """The Live Reader refuses a member's model at session.update, and its worker thread asks as that member."""
    import numpy as np

    import src.live_tts.server as live_server
    import src.main as main_module

    states = {"pocket-tts": "provider_missing", "piper/en_US-amy-medium": "downloaded"}
    monkeypatch.setattr(main_module.model_manager, "status",
                        lambda model_id: SimpleNamespace(state=SimpleNamespace(value=states[model_id])))
    monkeypatch.setattr(main_module, "_member_models_ok", {})

    class Router:
        """No models: it asks the member rule as TTSRouter does, and keeps who each synthesis ran for."""

        ran_for: list = []

        def check_model(self, model):
            main_module._member_tts_guard(model)

        def sample_rate_for(self, _model):
            return 24000

        def synthesize(self, **kwargs):
            self.ran_for.append(accounts.current_identity.get())
            self.check_model(kwargs["model"])
            return iter([np.full(1200, 0.25, dtype=np.float32)])

    router = Router()
    monkeypatch.setattr(main_module, "tts_router", router)
    monkeypatch.setattr(live_server, "live_tts_endpoint", _REAL_LIVE_ENDPOINT)
    live_server.reset_live_tts_state_for_tests()
    member = _member(users)

    def speak(ws, text) -> list[dict]:
        ws.send_json({"type": "input_text.append", "text": text})
        ws.send_json({"type": "input_text.commit"})
        events = []
        while not events or events[-1]["type"] not in ("response.done", "error"):
            events.append(ws.receive_json())
        return events

    try:
        with member.websocket_connect(_LIVE) as ws:
            assert ws.receive_json()["type"] == "session.created"
            ws.send_json({"type": "session.update", "session": {"model": "pocket-tts", "voice": "alba"}})
            refused = ws.receive_json()
            assert refused["type"] == "error" and refused["error"]["code"] == "model_not_available", refused
            ws.send_json({"type": "session.update", "session": {"model": "piper/en_US-amy-medium", "voice": "amy"}})
            assert ws.receive_json()["type"] == "session.updated"
            assert "response.output_audio.delta" in [event["type"] for event in speak(ws, "Hello there.")]
            # The model goes while the session is open: the worker's own check refuses the member too.
            states["piper/en_US-amy-medium"] = "provider_missing"
            main_module._member_models_ok.clear()
            assert speak(ws, "And again.")[-1]["error"]["code"] == "tts_error"
    finally:
        live_server.reset_live_tts_state_for_tests()
    assert [(who.username, who.role) for who in router.ran_for] == [("mia", "member")] * 2


def test_the_tts_guard_lets_a_member_use_tts_model_and_downloaded_models(users, monkeypatch):
    import src.main as main_module

    states = {"piper/en_US-amy-medium": "downloaded", "pocket-tts": "provider_missing"}
    monkeypatch.setattr(main_module.model_manager, "status",
                        lambda model_id: SimpleNamespace(state=SimpleNamespace(value=states[model_id])))
    monkeypatch.setattr(main_module, "_member_models_ok", {})
    token = accounts.current_identity.set(accounts.Identity(user_id=2, username="mia", role="member", via="session"))
    try:
        main_module.tts_router.check_model(users.settings.tts_model)
        main_module.tts_router.check_model("piper/en_US-amy-medium")
        with pytest.raises(accounts.ModelNotAvailableError):
            main_module.tts_router.check_model("pocket-tts")
        with pytest.raises(accounts.ModelNotAvailableError):
            list(main_module.tts_router.synthesize("Hi.", "pocket-tts", "alba"))
    finally:
        accounts.current_identity.reset(token)


# ── Races and small things ───────────────────────────────────────────────────


def test_a_ticket_raced_by_many_handshakes_works_once():
    import threading

    from src.middleware import WebSocketTickets

    tickets = WebSocketTickets()
    ticket = tickets.issue(accounts.Identity(user_id=5, username="mia", role="member", via="session"))
    results: list[bool] = []
    start = threading.Barrier(16)

    def take():
        start.wait()
        results.append(tickets.take(ticket)[0])

    threads = [threading.Thread(target=take) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results.count(True) == 1


def test_junk_names_never_push_out_a_name_under_attack():
    throttle = accounts.LoginThrottle(max_tracked=3)
    for n in range(20):
        throttle.record_failure("victim")
        throttle.record_failure(f"junk{n}")
    assert throttle.retry_after("victim") is not None, "the victim's delay stays"


def test_two_admins_demoting_each_other_at_once_leave_one(users):
    import threading

    store = users.store()
    a = users.add_user("ann", ADMIN_PASSWORD, "admin")
    b = users.add_user("bob", ADMIN_PASSWORD, "admin")
    first = store.find_user("admin")
    store.update_user(first["id"], role="member")
    start = threading.Barrier(2)
    done: list[bool] = []

    def demote(user_id):
        start.wait()
        done.append(store.change_keeping_an_admin(user_id, {"role": "member"}))

    threads = [threading.Thread(target=demote, args=(user["id"],)) for user in (a, b)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(done) == [False, True]
    assert len(store.enabled_admins()) == 1


def test_a_name_with_a_line_break_is_logged_and_kept_on_one_line(users, caplog, monkeypatch):
    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 1)
    crlf = chr(13) + chr(10)
    with caplog.at_level(logging.WARNING):
        users.client().post("/api/auth/login", json={"username": f"x{crlf}FAKE login ok", "password": "nope nope"})
    stored = users.store().events()[0]["username_tried"]
    assert crlf not in stored and "FAKE login ok" in stored
    assert all(crlf not in record.getMessage() for record in caplog.records)


def test_create_admin_disables_the_untouched_default_admin(users, monkeypatch):
    from src.auth import __main__ as cli

    users.store()  # the first start made admin/admin
    answers = iter(["cli admin password", "cli admin password"])
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt="": next(answers))
    assert cli.main(["create-admin", "--username", "root"]) == 0
    assert users.store().find_user("admin")["disabled"] == 1
    refused = users.client(client=("127.0.0.1", 50000)).post(
        "/api/auth/login", json={"username": "admin", "password": "admin"})
    assert refused.status_code == 401


# ── API tokens ───────────────────────────────────────────────────────────────


def _token_for(users, name: str, role: str = "member", **body) -> str:
    """Sign in as a new account and make it a token through the API."""
    users.add_user(name, MEMBER_PASSWORD, role)
    made = users.sign_in(name, MEMBER_PASSWORD).post("/api/auth/tokens", json={"name": "script", **body})
    assert made.status_code == 201, made.text
    return made.json()["token"]


def _bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def test_a_token_is_shown_once_and_only_its_hash_and_prefix_are_kept(users):
    users.add_user("mia", MEMBER_PASSWORD)
    c = users.sign_in("mia", MEMBER_PASSWORD)
    made = c.post("/api/auth/tokens", json={"name": "Home Assistant", "expires_days": 30})
    assert made.status_code == 201
    body = made.json()
    token = body["token"]
    assert token.startswith("os_") and len(token) >= 40
    assert body["prefix"] == token[:11] and body["name"] == "Home Assistant"
    assert body["expires_at"] and body["last_used_at"] is None
    listed = c.get("/api/auth/tokens").json()["tokens"]
    assert [t["prefix"] for t in listed] == [token[:11]]
    assert all("token" not in t for t in listed), "the token itself is never listed"
    raw = users.db.read_bytes()
    assert token.encode() not in raw and accounts.token_hash(token).encode() in raw


def test_a_token_is_its_users_identity_and_role_on_http_and_websockets(users):
    token = _token_for(users, "mia")
    c = users.client(headers={})
    me = c.get("/api/auth/me", headers=_bearer(token)).json()
    assert me["user"]["username"] == "mia" and me["user"]["role"] == "member" and me["via"] == "token"
    assert c.get("/api/auth/sessions", headers=_bearer(token)).status_code == 200
    assert c.get("/api/auth/users", headers=_bearer(token)).json()["error"]["code"] == "admin_required"
    with users.client(headers=_bearer(token)).websocket_connect(_LIVE) as ws:
        assert ws.receive_text() == "hello mia"
    admin_token = _token_for(users, "boss", "admin")
    assert c.get("/api/auth/users", headers=_bearer(admin_token)).status_code == 200


def test_a_bearer_scheme_is_case_insensitive(users):
    token = _token_for(users, "mia")
    for scheme in ("Bearer", "bearer", "BEARER"):
        assert users.client(headers={}).get("/api/auth/sessions", headers={"Authorization": f"{scheme} {token}"}
                                            ).status_code == 200


# ── An open WebSocket ends with its sign-in ──────────────────────────────────

_GONE = {"type": "websocket.close", "code": 4001, "reason": "Sign in to continue"}


@pytest.fixture
def open_socket(users, monkeypatch):
    """A Live Reader route that stays open and echoes; ``left`` gets the code each handler's socket ended with."""
    from starlette.websockets import WebSocketDisconnect

    import src.live_tts.server as live_server

    left: list[int] = []

    async def session(websocket, **_kwargs):
        await websocket.accept()
        await websocket.send_text("open")
        try:
            while True:
                await websocket.send_text(await websocket.receive_text())
        except WebSocketDisconnect as gone:
            left.append(gone.code)

    monkeypatch.setattr(live_server, "live_tts_endpoint", session)
    return left


@pytest.mark.parametrize("how", ["sign out", "sign out everywhere else", "password change elsewhere", "disable",
                                 "delete", "role", "password reset", "two-step reset"])
def test_an_open_websocket_closes_when_its_session_ends(users, open_socket, how):
    admin = _admin(users)
    member = _member(users)
    mia = users.store().find_user("mia")["id"]
    with member.websocket_connect(_LIVE) as ws:
        assert ws.receive_text() == "open"
        # A change to someone else leaves it open.
        assert admin.post("/api/auth/users", json={"username": "kim", "password": MEMBER_PASSWORD}).status_code == 201
        ws.send_text("still here")
        assert ws.receive_text() == "still here"
        if how == "sign out":
            done = member.post("/api/auth/logout")
        elif how == "sign out everywhere else":
            done = users.sign_in("mia", MEMBER_PASSWORD).delete("/api/auth/sessions")
        elif how == "password change elsewhere":
            done = users.sign_in("mia", MEMBER_PASSWORD).post(
                "/api/auth/password", json={"current": MEMBER_PASSWORD, "new": "another long password"})
        elif how == "disable":
            done = admin.patch(f"/api/auth/users/{mia}", json={"disabled": True})
        elif how == "delete":
            done = admin.delete(f"/api/auth/users/{mia}")
        elif how == "role":
            done = admin.patch(f"/api/auth/users/{mia}", json={"role": "admin"})
        elif how == "password reset":
            done = admin.patch(f"/api/auth/users/{mia}", json={"password": "a temporary password"})
        else:
            done = admin.delete(f"/api/auth/users/{mia}/two-step")
        assert done.status_code in (200, 204), done.text
        assert ws.receive() == _GONE
    assert open_socket == [4001]


@pytest.mark.parametrize("opened_with", ["token", "ticket of a token", "ticket of a session"])
def test_an_open_websocket_closes_when_its_token_or_its_tickets_issuer_ends(users, open_socket, opened_with):
    token = _token_for(users, "mia")
    signed_in = users.sign_in("mia", MEMBER_PASSWORD)
    if opened_with == "token":
        client, url = users.client(headers=_bearer(token)), _LIVE
    else:
        issuer = signed_in if opened_with.endswith("session") else users.client(headers=_bearer(token))
        ticket = issuer.post("/api/auth/ws-ticket").json()["ticket"]
        client, url = users.client(headers={}), f"{_LIVE}?ticket={ticket}"
    with client.websocket_connect(url) as ws:
        assert ws.receive_text() == "open"
        if opened_with.endswith("session"):
            assert signed_in.post("/api/auth/logout").status_code == 204
        else:
            token_id = signed_in.get("/api/auth/tokens").json()["tokens"][0]["id"]
            assert signed_in.delete(f"/api/auth/tokens/{token_id}").status_code == 204
        assert ws.receive() == _GONE
    assert open_socket == [4001]


def test_an_open_websocket_notices_within_seconds_what_no_request_told_it(users, open_socket, monkeypatch):
    """The CLI's password reset, or a token's expiry: nothing asks the server, so each socket asks from time to time."""
    import src.middleware as mw

    monkeypatch.setattr(mw, "WS_RECHECK_S", 0.05)
    token = _token_for(users, "mia")
    store = users.store()
    with users.client(headers=_bearer(token)).websocket_connect(_LIVE) as ws:
        assert ws.receive_text() == "open"
        time.sleep(0.2)
        ws.send_text("asked, and still signed in")
        assert ws.receive_text() == "asked, and still signed in"
        store._run("UPDATE api_tokens SET expires_at = ? WHERE token_hash = ?",
                   (time.time() - 1, accounts.token_hash(token)))
        assert ws.receive() == _GONE
    assert open_socket == [4001]


def test_a_real_server_closes_an_open_websocket_with_4001_when_its_token_is_revoked(users, open_socket):
    """Through uvicorn, as deployed: the client gets the Close frame and the route reads the disconnect."""
    import socket
    import threading

    import uvicorn
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.client import connect

    import src.middleware as mw

    token = _token_for(users, "mia")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(users.app, host="127.0.0.1", port=port, lifespan="off",
                                           log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 20
        while not server.started:
            assert thread.is_alive() and time.monotonic() < deadline, "uvicorn did not start"
            time.sleep(0.05)
        # proxy=None: websockets follows the host's proxy settings by default.
        with connect(f"ws://127.0.0.1:{port}/v1/audio/speech/stream", additional_headers=_bearer(token),
                     open_timeout=5, close_timeout=5, proxy=None) as ws:
            assert ws.recv(timeout=5) == "open"
            ws.send("still here")
            assert ws.recv(timeout=5) == "still here"
            store = users.store()
            store.delete_token(store.find_token(accounts.token_hash(token))["id"])
            mw.recheck_open_websockets()
            with pytest.raises(ConnectionClosed) as closed:
                ws.recv(timeout=5)
            assert (closed.value.rcvd.code, closed.value.rcvd.reason) == (4001, "Sign in to continue")
    finally:
        server.should_exit = True
        thread.join(timeout=15)
    assert not thread.is_alive(), "uvicorn did not stop"
    assert open_socket == [4001]


@pytest.mark.parametrize("how", ["revoked", "expired", "disabled", "unknown"])
def test_a_revoked_expired_or_disabled_users_token_gets_401_and_4001(users, how):
    token = _token_for(users, "mia")
    store = users.store()
    row = store.find_token(accounts.token_hash(token))
    if how == "revoked":
        store.delete_token(row["id"])
    elif how == "expired":
        store._run("UPDATE api_tokens SET expires_at = ? WHERE id = ?", (time.time() - 1, row["id"]))
    elif how == "disabled":
        store.update_user(row["user_id"], disabled=1)
    else:
        token = token[:-4] + "zzzz"
    refused = users.client(headers={}).get("/api/history", headers=_bearer(token))
    assert refused.status_code == 401 and refused.headers["www-authenticate"] == 'Bearer error="invalid_token"'
    with users.client(headers=_bearer(token)).websocket_connect(_LIVE) as ws:
        assert ws.receive() == {"type": "websocket.close", "code": 4001, "reason": "Sign in to continue"}


def test_wrong_tokens_and_tickets_are_locked_out_but_a_valid_token_or_ticket_never_is(users, monkeypatch):
    """Wrong tokens and tickets from one address lock that address out for more of them (HTTP 429, and 429 on a
    handshake); a valid token or ticket from the same address goes on working, as a session does."""
    from starlette.testclient import WebSocketDenialResponse

    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 2)
    token = _token_for(users, "mia")
    c = users.client(headers={})
    for _ in range(2):
        assert c.get("/api/history", headers=_bearer("os_guess")).status_code == 401
    locked = c.get("/api/history", headers=_bearer("os_guess"))
    assert locked.status_code == 429 and locked.json()["error"]["code"] == "auth_locked"
    for _ in range(40):
        with pytest.raises(WebSocketDenialResponse) as refused:
            with users.client(headers={}).websocket_connect(_LIVE + "?ticket=wrong"):
                pytest.fail("a wrong ticket opened a socket")
        assert refused.value.status_code == 429
    assert c.get("/api/auth/sessions", headers=_bearer(token)).status_code == 200
    with users.client(headers=_bearer(token)).websocket_connect(_LIVE) as ws:
        assert ws.receive_text() == "hello mia"
    ticket = c.post("/api/auth/ws-ticket", headers=_bearer(token)).json()["ticket"]
    with users.client(headers={}).websocket_connect(f"{_LIVE}?ticket={ticket}") as ws:
        assert ws.receive_text() == "hello mia"
    session = users.sign_in("mia", MEMBER_PASSWORD, client=("10.1.2.3", 50000))
    assert session.get("/api/auth/sessions").status_code == 200


def test_an_admin_token_cannot_manage_users_or_revoke_others_tokens(users):
    """Creating, changing and deleting accounts, and revoking someone else's token, need a signed-in browser with a
    recent password: an admin's API token alone gets 403 session_required. It may still read, and revoke its own."""
    admin_token = _token_for(users, "boss", "admin")
    mia_token = _token_for(users, "mia")
    mia = users.store().find_user("mia")
    mia_token_id = users.store().list_tokens(mia["id"])[0]["id"]
    c = users.client(headers=_bearer(admin_token))
    refused = [
        c.post("/api/auth/users", json={"username": "kim", "password": "a first password", "role": "admin"}),
        c.patch(f"/api/auth/users/{mia['id']}", json={"password": "another password here"}),
        c.patch(f"/api/auth/users/{mia['id']}", json={"disabled": True}),
        c.delete(f"/api/auth/users/{mia['id']}"),
        c.delete(f"/api/auth/tokens/{mia_token_id}"),
    ]
    assert [(r.status_code, r.json()["error"]["code"]) for r in refused] == [(403, "session_required")] * 5
    assert users.store().find_user("kim") is None
    assert users.client(headers=_bearer(mia_token)).get("/api/auth/sessions").status_code == 200, "nothing changed"
    assert c.get("/api/auth/users").status_code == 200
    own = users.store().list_tokens(users.store().find_user("boss")["id"])[0]["id"]
    assert c.delete(f"/api/auth/tokens/{own}").status_code == 204


def test_a_password_reset_by_an_admin_revokes_the_accounts_api_tokens(users):
    token = _token_for(users, "mia")
    mia = users.store().find_user("mia")
    admin = _admin(users)
    assert admin.patch(f"/api/auth/users/{mia['id']}", json={"role": "member"}).status_code == 200
    assert users.client(headers=_bearer(token)).get("/api/auth/sessions").status_code == 200, "a role change keeps it"
    assert admin.patch(f"/api/auth/users/{mia['id']}", json={"password": "another password here"}).status_code == 200
    assert users.client(headers=_bearer(token)).get("/api/auth/sessions").status_code == 401
    assert users.store().list_tokens(mia["id"]) == []


def test_the_token_cap_holds_when_many_are_made_at_once(users, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from src.auth import routes as auth_routes

    users.add_user("mia", MEMBER_PASSWORD)
    store = users.store()
    mia = store.find_user("mia")
    real_count = store.count_tokens

    def slow_count(user_id):
        n = real_count(user_id)
        time.sleep(0.002)  # widen the gap between the count and the insert
        return n

    monkeypatch.setattr(store, "count_tokens", slow_count)

    def make(n):
        return store.create_token(user_id=mia["id"], name=f"t{n}", token_hash=f"h{n}", prefix="os_x", now=time.time(),
                                  expires_at=None, cap=auth_routes.TOKENS_PER_USER)

    with ThreadPoolExecutor(max_workers=16) as pool:
        made = [row for row in pool.map(make, range(60)) if row is not None]
    assert len(made) == auth_routes.TOKENS_PER_USER == real_count(mia["id"])
    c = users.sign_in("mia", MEMBER_PASSWORD)
    over = c.post("/api/auth/tokens", json={"name": "one more"})
    assert over.status_code == 409 and over.json()["error"]["code"] == "too_many_tokens"


def test_last_used_is_written_at_most_once_a_minute(users, monkeypatch):
    token = _token_for(users, "mia")
    store = users.store()
    writes = []
    real = store.touch_token
    monkeypatch.setattr(store, "touch_token", lambda token_id, now: (writes.append(now), real(token_id, now)))
    c = users.client(headers=_bearer(token))
    for _ in range(3):
        assert c.get("/api/auth/sessions").status_code == 200
    assert len(writes) == 1
    store._run("UPDATE api_tokens SET last_used_at = ?", (time.time() - 61,))
    c.get("/api/auth/sessions")
    assert len(writes) == 2
    assert c.get("/api/auth/tokens").json()["tokens"][0]["last_used_at"]


def test_making_a_token_needs_a_fresh_sign_in_in_a_browser(users):
    users.add_user("mia", MEMBER_PASSWORD)
    c = users.sign_in("mia", MEMBER_PASSWORD)
    token = c.post("/api/auth/tokens", json={"name": "one"}).json()["token"]
    by_token = users.client(headers={}).post("/api/auth/tokens", json={"name": "two"}, headers=_bearer(token))
    assert by_token.status_code == 400 and by_token.json()["error"]["code"] == "not_a_session"
    users.store()._run("UPDATE sessions SET authenticated_at = ?", (time.time() - 16 * 60,))
    stale = c.post("/api/auth/tokens", json={"name": "two"})
    assert stale.status_code == 403 and stale.json()["error"]["code"] == "reauth_required"
    assert c.post("/api/auth/reauth", json={"password": MEMBER_PASSWORD}).status_code == 200
    assert c.post("/api/auth/tokens", json={"name": "two"}).status_code == 201
    assert c.post("/api/auth/tokens", json={"name": ""}).status_code == 422
    assert c.post("/api/auth/tokens", json={"name": "x", "expires_days": 0}).status_code == 422


def test_you_revoke_your_own_tokens_and_an_admin_anyones(users):
    token = _token_for(users, "mia")
    mia = users.sign_in("mia", MEMBER_PASSWORD)
    kim_token = _token_for(users, "kim")
    kim_id = users.store().find_token(accounts.token_hash(kim_token))["id"]
    assert mia.delete(f"/api/auth/tokens/{kim_id}").status_code == 404, "not another member's"
    own_id = mia.get("/api/auth/tokens").json()["tokens"][0]["id"]
    assert mia.delete(f"/api/auth/tokens/{own_id}").status_code == 204
    assert users.client(headers={}).get("/api/auth/sessions", headers=_bearer(token)).status_code == 401
    admin = _admin(users)
    kim = users.store().find_user("kim")
    listed = admin.get(f"/api/auth/users/{kim['id']}/tokens").json()["tokens"]
    assert [t["id"] for t in listed] == [kim_id] and listed[0]["username"] == "kim"
    assert admin.delete(f"/api/auth/tokens/{kim_id}").status_code == 204
    assert users.client(headers={}).get("/api/auth/sessions", headers=_bearer(kim_token)).status_code == 401
    assert mia.get(f"/api/auth/users/{kim['id']}/tokens").json()["error"]["code"] == "admin_required"


# ── Known devices ────────────────────────────────────────────────────────────

CEILING = 5


def _low_ceiling(users, monkeypatch) -> None:
    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 0)
    monkeypatch.setattr(accounts, "NAME_CEILING", CEILING)
    monkeypatch.setattr(accounts, "name_throttle", accounts.LoginThrottle(free=CEILING, max_delay_s=5.0))


def _guess_from_many_addresses(users, name: str, start: int = 0) -> None:
    for n in range(start, start + CEILING):
        c = users.client(client=(f"10.0.{n // 250}.{n % 250 + 1}", 50000))
        assert c.post("/api/auth/login", json={"username": name, "password": "wrong wrong"}).status_code == 401


def _login(c: TestClient, name: str = "mia", password: str = MEMBER_PASSWORD):
    return c.post("/api/auth/login", json={"username": name, "password": password})


def _device_tokens(c: TestClient) -> dict[int, str]:
    """The device token the browser holds for each account."""
    return accounts.device_tokens(SimpleNamespace(cookies={accounts.DEVICE_COOKIE: c.cookies.get(accounts.DEVICE_COOKIE)
                                                           or ""}))


def _device_cookie(response) -> str:
    return next(value for name, value in response.headers.multi_items()
                if name == "set-cookie" and value.startswith(f"{accounts.DEVICE_COOKIE}="))


def test_guesses_from_many_addresses_never_keep_a_known_device_out(users, monkeypatch):
    """Past the ceiling a refused try isn't counted, so a guesser with enough addresses always tried first when a
    wait ended: a browser that signed in to the account before skips that wait."""
    _low_ceiling(users, monkeypatch)
    users.add_user("mia", MEMBER_PASSWORD)
    home = users.sign_in("mia", MEMBER_PASSWORD, client=("192.168.1.20", 50000))
    assert home.cookies.get(accounts.DEVICE_COOKIE)
    assert home.post("/api/auth/logout").status_code == 204
    for round_ in range(3):
        _guess_from_many_addresses(users, "mia", start=round_ * CEILING)
        stranger = _login(users.client(client=("192.168.1.99", 50000)))
        assert stranger.status_code == 429 and stranger.json()["error"]["code"] == "login_delayed", \
            "an unknown device still waits"
        assert _login(home).status_code == 200, "the known device signs in at once"
        assert home.post("/api/auth/logout").status_code == 204
        accounts.name_throttle.clear()


def test_a_known_device_takes_its_turn_apart_from_a_guess_being_checked(users, monkeypatch):
    from src.auth.limits import sign_in_limits

    users.add_user("mia", MEMBER_PASSWORD)
    home = users.sign_in("mia", MEMBER_PASSWORD, client=("192.168.1.20", 50000))
    home.post("/api/auth/logout")
    assert sign_in_limits.enter("10.9.9.9", "mia")  # a guess for mia is being checked meanwhile
    try:
        busy = _login(users.client(client=("192.168.1.99", 50000)))
        assert busy.status_code == 429 and busy.json()["error"]["code"] == "auth_busy"
        assert _login(home).status_code == 200
    finally:
        sign_in_limits.leave("10.9.9.9", "mia")


def test_a_known_device_still_waits_for_its_own_failures_and_its_address_lockout(users, monkeypatch):
    _low_ceiling(users, monkeypatch)
    users.add_user("mia", MEMBER_PASSWORD)
    home = users.sign_in("mia", MEMBER_PASSWORD, client=("192.168.1.20", 50000))
    for _ in range(3):
        assert _login(home, password="wrong wrong").status_code == 401
    held = _login(home)
    assert held.status_code == 429 and held.json()["error"]["code"] == "login_delayed", "the per-address delay"
    accounts.login_throttle.clear()
    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 2)
    for _ in range(2):
        _login(home, password="wrong wrong")
    locked = _login(home)
    assert locked.status_code == 429 and locked.json()["error"]["code"] == "auth_locked", "the address lockout"


def test_a_mark_for_another_account_or_an_unknown_one_doesnt_skip_the_ceiling(users, monkeypatch):
    _low_ceiling(users, monkeypatch)
    users.add_user("mia", MEMBER_PASSWORD)
    users.add_user("kim", MEMBER_PASSWORD)
    kims = users.sign_in("kim", MEMBER_PASSWORD, client=("192.168.1.30", 50000))
    _guess_from_many_addresses(users, "mia")
    assert _login(kims).status_code == 429, "kim's browser isn't known to mia"
    made_up = users.client(client=("192.168.1.31", 50000), cookies={accounts.DEVICE_COOKIE: "made-up-id"})
    assert _login(made_up).status_code == 429


@pytest.mark.parametrize("how", ["sign_out_everywhere", "password_change", "admin_password", "admin_disable",
                                 "cli_reset", "forget"])
def test_a_forgotten_mark_doesnt_skip_the_ceiling(users, monkeypatch, how):
    _low_ceiling(users, monkeypatch)
    users.add_user("mia", MEMBER_PASSWORD)
    home = users.sign_in("mia", MEMBER_PASSWORD, client=("192.168.1.20", 50000))
    laptop = users.sign_in("mia", MEMBER_PASSWORD, client=("192.168.1.21", 50000))
    mia = users.store().find_user("mia")
    password = MEMBER_PASSWORD
    if how == "sign_out_everywhere":
        assert laptop.delete("/api/auth/sessions").json() == {"ended": 1}
    elif how == "password_change":
        password = "a brand new password"
        assert laptop.post("/api/auth/password", json={"current": MEMBER_PASSWORD, "new": password}).status_code == 200
    elif how == "admin_password":
        password = "set by the admin"
        assert _admin(users).patch(f"/api/auth/users/{mia['id']}", json={"password": password}).status_code == 200
    elif how == "admin_disable":
        admin = _admin(users)
        admin.patch(f"/api/auth/users/{mia['id']}", json={"disabled": True})
        admin.patch(f"/api/auth/users/{mia['id']}", json={"disabled": False})
    elif how == "cli_reset":
        from src.auth import __main__ as cli

        password = "a fresh cli password"
        monkeypatch.setattr(cli, "settings", users.settings)
        monkeypatch.setattr(cli.getpass, "getpass", lambda prompt="": password)
        assert cli.main(["reset-password", "mia"]) == 0
    else:
        device = next(d for d in laptop.get("/api/auth/sessions").json()["devices"] if not d["current"])
        assert laptop.delete(f"/api/auth/devices/{device['id']}").status_code == 204
        assert laptop.delete(f"/api/auth/devices/{device['id']}").status_code == 404
    kept = {"sign_out_everywhere", "password_change", "forget"}
    assert len(users.store().list_devices(mia["id"])) == (1 if how in kept else 0), "only the browser that asked"
    _guess_from_many_addresses(users, "mia")
    assert _login(home, password=password).status_code == 429


def test_deleting_an_account_deletes_its_known_devices(users):
    mia = _member(users)
    mia_id = users.store().find_user("mia")["id"]
    assert users.store().list_devices(mia_id)
    assert _admin(users).delete(f"/api/auth/users/{mia_id}").status_code == 204
    assert users.store()._all("SELECT * FROM known_devices WHERE user_id = ?", (mia_id,)) == []
    assert mia.cookies.get(accounts.DEVICE_COOKIE)


def test_the_device_mark_is_random_hashed_at_rest_and_a_host_only_httponly_secure_strict_cookie(users):
    users.add_user("mia", MEMBER_PASSWORD)
    response = _login(users.client())
    cookie = _device_cookie(response)
    name, _, rest = cookie.partition("=")
    value = rest.split(";")[0]
    attributes = {part.strip().split("=")[0].lower(): part.strip() for part in rest.split(";")[1:]}
    mia_id = users.store().find_user("mia")["id"]
    uid, _, token = value.partition(".")
    assert name == "__Host-os_device" and uid == str(mia_id) and len(token) >= 43
    assert "httponly" in attributes and "secure" in attributes and "domain" not in attributes
    assert attributes["samesite"].lower() == "samesite=strict" and attributes["path"] == "Path=/"
    raw = users.db.read_bytes()
    assert token.encode() not in raw
    assert accounts.token_hash(token).encode() in raw
    second = _login(users.client())
    assert second.headers["set-cookie"] and _device_cookie(second).split(";")[0] != cookie.split(";")[0]
    wrong = _login(users.client(), password="wrong wrong")
    assert "set-cookie" not in wrong.headers, "only a sign-in that succeeds marks the browser"


def test_one_browser_holds_a_token_of_its_own_for_each_account_and_lists_it(users, monkeypatch):
    """A shared browser used to keep one id for every account that signed in on it, so one account could read it and
    skip another's ceiling from anywhere: each account now has its own token, new at each of its sign-ins."""
    _low_ceiling(users, monkeypatch)
    users.add_user("mia", MEMBER_PASSWORD)
    users.add_user("kim", MEMBER_PASSWORD)
    store = users.store()
    mia_id, kim_id = store.find_user("mia")["id"], store.find_user("kim")["id"]
    shared = users.sign_in("mia", MEMBER_PASSWORD, headers={**ORIGIN, "user-agent": "Tablet"})
    mias = _device_tokens(shared)[mia_id]
    shared.post("/api/auth/logout")
    assert _login(shared, "kim").status_code == 200
    tokens = _device_tokens(shared)
    assert list(tokens) == [kim_id, mia_id] and tokens[mia_id] == mias and tokens[kim_id] != mias
    assert store.find_device(mia_id, accounts.token_hash(tokens[kim_id])) is None, "kim's token isn't mia's"
    assert store.find_device(kim_id, accounts.token_hash(mias)) is None
    shared.post("/api/auth/logout")
    _guess_from_many_addresses(users, "mia", start=50)
    assert _login(shared, "mia").status_code == 200, "mia's own token, though kim's comes first"
    assert _device_tokens(shared)[mia_id] != mias, "a new token at each sign-in"
    assert store.find_device(mia_id, accounts.token_hash(mias)) is None, "the old one stops working"
    _guess_from_many_addresses(users, "mia")
    kims_copy = users.client(client=("10.20.0.2", 1), cookies={
        accounts.DEVICE_COOKIE: f"{mia_id}.{tokens[kim_id]}~{kim_id}.{tokens[kim_id]}"})
    assert _login(kims_copy).status_code == 429, "kim's token never stands for mia"
    stale = users.client(client=("10.20.0.3", 1), cookies={accounts.DEVICE_COOKIE: f"{mia_id}.{mias}"})
    assert _login(stale).status_code == 429, "nor mia's replaced one"
    devices = shared.get("/api/auth/sessions").json()["devices"]
    assert [(d["user_agent"], d["current"]) for d in devices] == [("Tablet", True)]
    assert set(devices[0]) == {"id", "created_at", "last_used_at", "user_agent", "current"}


def test_an_account_keeps_a_few_known_devices_the_least_recently_used_go(users, monkeypatch):
    monkeypatch.setattr(accounts, "DEVICES_PER_ACCOUNT", 2)
    users.add_user("mia", MEMBER_PASSWORD)
    oldest = users.sign_in("mia", MEMBER_PASSWORD)
    users.store()._run("UPDATE known_devices SET last_used_at = last_used_at - 100")
    users.sign_in("mia", MEMBER_PASSWORD)
    users.sign_in("mia", MEMBER_PASSWORD)
    mia_id = users.store().find_user("mia")["id"]
    kept = users.store().list_devices(mia_id)
    assert len(kept) == 2
    assert accounts.token_hash(_device_tokens(oldest)[mia_id]) not in {d["id_hash"] for d in kept}


@pytest.mark.parametrize("planted", ["attacker-chosen-device-id", "2." + "a" * 43])
def test_a_mark_the_browser_had_before_signing_in_is_never_taken(users, planted):
    users.add_user("mia", MEMBER_PASSWORD)
    c = users.client(cookies={accounts.DEVICE_COOKIE: planted})
    response = _login(c)
    assert response.status_code == 200
    assert planted not in _device_cookie(response)
    mia_id = users.store().find_user("mia")["id"]
    token = planted.rpartition(".")[2]
    assert users.store().find_device(mia_id, accounts.token_hash(token)) is None
    assert users.store().find_device(mia_id, accounts.token_hash(planted)) is None
    assert len(users.store().list_devices(mia_id)) == 1


def test_a_known_device_unused_for_a_year_is_forgotten(users, monkeypatch):
    _low_ceiling(users, monkeypatch)
    users.add_user("mia", MEMBER_PASSWORD)
    home = users.sign_in("mia", MEMBER_PASSWORD)
    home.post("/api/auth/logout")
    users.store()._run("UPDATE known_devices SET last_used_at = last_used_at - ?", (accounts.DEVICE_DAYS * 86400,))
    _guess_from_many_addresses(users, "mia")
    assert _login(home).status_code == 429
