"""Two-step sign-in: authenticator codes (TOTP), recovery codes, passkeys, the pending sign-in and what each one
protects. Each protection has a test that fails when the protection is taken out. The passkeys come from a software
authenticator below (an ES256 key, "none" attestation), as a browser would send them."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import stat
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cbor2
import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec

from src.auth import core as accounts
from src.auth import twostep, twostep_routes
from tests.test_auth import (  # noqa: F401 - the fixture
    ADMIN_PASSWORD,
    MEMBER_PASSWORD,
    ORIGIN,
    users,
)

pytestmark = pytest.mark.real_auth

HOST = "speech.example.com"
SITE = f"https://{HOST}"
_LIVE = "wss://testserver/v1/audio/speech/stream"


@pytest.fixture
def clock(monkeypatch):
    """The time the second-step routes check codes at: each test moves it on 30 s for a new code."""
    now = SimpleNamespace(t=1_800_000_000.0)
    monkeypatch.setattr(twostep_routes, "time", SimpleNamespace(time=lambda: now.t))
    return now


def _code(secret: bytes, clock, ahead: int = 1) -> str:
    """The code of a step not used yet: the clock moves on first."""
    clock.t += 30 * ahead
    return twostep.totp(secret, clock.t)


def _secret(text: str) -> bytes:
    raw = text.replace(" ", "")
    return base64.b32decode(raw + "=" * (-len(raw) % 8))


PW = {"password": MEMBER_PASSWORD}


def _turn_on_totp(c, clock, password: str | None = None) -> tuple[bytes, list[str]]:
    """Set up the authenticator app with ``password`` (None: without one)."""
    started = c.post("/api/auth/two-step/totp", json={"password": password} if password else {})
    assert started.status_code == 200, started.text
    secret = _secret(started.json()["secret"])
    confirmed = c.post("/api/auth/two-step/totp/confirm", json={"code": _code(secret, clock)})
    assert confirmed.status_code == 200, confirmed.text
    return secret, confirmed.json()["recovery_codes"]


def _member_with_totp(users, clock, name: str = "mia"):
    users.add_user(name, MEMBER_PASSWORD)
    c = users.sign_in(name, MEMBER_PASSWORD)
    secret, codes = _turn_on_totp(c, clock, MEMBER_PASSWORD)
    return c, secret, codes


def _password_step(users, name: str = "mia", password: str = MEMBER_PASSWORD, **kwargs):
    c = users.client(**kwargs)
    first = c.post("/api/auth/login", json={"username": name, "password": password})
    assert first.status_code == 200, first.text
    assert first.json()["second_step_required"] is True and first.json()["user"] is None
    return c, first


# ── TOTP itself ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("at", "expected"), [
    (59, "94287082"), (1111111109, "07081804"), (1111111111, "14050471"), (1234567890, "89005924"),
    (2000000000, "69279037"), (20000000000, "65353130"),
])
def test_totp_matches_the_rfc_6238_sha1_vectors(at, expected):
    assert twostep.totp(b"12345678901234567890", at, digits=8) == expected


def test_a_code_works_one_step_either_side_and_no_further():
    key = b"12345678901234567890"
    at = 1_700_000_000
    for drift in (-30, 0, 30):
        assert twostep.matching_step(key, twostep.totp(key, at + drift), at) == int((at + drift) // 30)
    for drift in (-60, 60):
        assert twostep.matching_step(key, twostep.totp(key, at + drift), at) is None
    assert twostep.matching_step(key, "12345", at) is None
    assert twostep.matching_step(key, "１２３４５６", at) is None, "only ASCII digits"


# ── Turning it on ────────────────────────────────────────────────────────────


def test_it_is_off_for_every_account_until_turned_on(users):
    users.add_user("mia", MEMBER_PASSWORD)
    c = users.sign_in("mia", MEMBER_PASSWORD)
    status = c.get("/api/auth/two-step").json()
    assert status["enabled"] is False and status["totp"] is False and status["passkeys"] == []
    admin = users.store().find_user("admin")
    assert not users.store().has_two_step(admin["id"])


def test_the_app_is_on_only_after_one_code_is_confirmed_and_then_recovery_codes_show_once(users, clock):
    users.add_user("mia", MEMBER_PASSWORD)
    c = users.sign_in("mia", MEMBER_PASSWORD)
    other = users.sign_in("mia", MEMBER_PASSWORD)
    started = c.post("/api/auth/two-step/totp", json=PW)
    body = started.json()
    assert started.headers["cache-control"] == "no-store"
    assert body["uri"].startswith("otpauth://totp/Open%20Speech%3Amia?secret=")
    assert body["qr_svg"].startswith("<svg") and 'xmlns="http://www.w3.org/2000/svg"' in body["qr_svg"]
    secret = _secret(body["secret"])
    assert body["uri"].split("secret=")[1].split("&")[0] == twostep.secret_text(secret)
    # Not on yet: the password alone still signs in.
    assert users.client().post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD}
                               ).json()["user"]["username"] == "mia"
    wrong = c.post("/api/auth/two-step/totp/confirm", json={"code": "000000"})
    assert wrong.status_code == 422 and wrong.json()["error"]["code"] == "wrong_code"
    confirmed = c.post("/api/auth/two-step/totp/confirm", json={"code": _code(secret, clock)}).json()
    assert confirmed["enabled"] is True and confirmed["totp"] is True
    assert len(confirmed["recovery_codes"]) == 10 and len(set(confirmed["recovery_codes"])) == 10
    assert confirmed["recovery_codes_left"] == 10
    assert "recovery_codes" not in c.get("/api/auth/two-step").json(), "shown once"
    assert other.get("/api/auth/sessions").status_code == 401, "the other sessions signed in with the password only"
    assert c.get("/api/auth/sessions").status_code == 200
    assert c.post("/api/auth/two-step/totp", json={**PW, "code": _code(secret, clock)}).json()["error"]["code"] \
        == "already_on"


def test_turning_it_on_needs_the_password_and_a_browser(users, clock):
    users.add_user("mia", MEMBER_PASSWORD)
    c = users.sign_in("mia", MEMBER_PASSWORD)
    assert c.post("/api/auth/two-step/totp", json={}).status_code == 422, "a fresh session alone isn't enough"
    wrong = c.post("/api/auth/two-step/totp", json={"password": "not the password"})
    assert wrong.status_code == 403 and wrong.json()["error"]["code"] == "wrong_password"
    token = c.post("/api/auth/tokens", json={"name": "script"}).json()["token"]
    script = users.client(headers={**ORIGIN, "Authorization": f"Bearer {token}"})
    assert script.post("/api/auth/two-step/totp", json=PW).json()["error"]["code"] == "not_a_session"
    assert not users.store().get_totp(users.store().find_user("mia")["id"])
    # The password is a fresh sign-in: confirming within the next minutes asks nothing more.
    users.store()._run("UPDATE sessions SET authenticated_at = ?", (time.time() - 16 * 60,))
    _turn_on_totp(c, clock, MEMBER_PASSWORD)


def test_confirming_the_app_counts_wrong_codes(users, clock, monkeypatch):
    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 0)
    now = [1000.0]
    monkeypatch.setattr(accounts, "time", SimpleNamespace(monotonic=lambda: now[0], time=time.time))
    users.add_user("mia", MEMBER_PASSWORD)
    c = users.sign_in("mia", MEMBER_PASSWORD)
    secret = _secret(c.post("/api/auth/two-step/totp", json=PW).json()["secret"])
    for _ in range(3):
        assert c.post("/api/auth/two-step/totp/confirm", json={"code": "000000"}).status_code == 422
    held = c.post("/api/auth/two-step/totp/confirm", json={"code": _code(secret, clock)})
    assert held.status_code == 429 and held.json()["error"]["code"] == "login_delayed"


# ── Secrets at rest ──────────────────────────────────────────────────────────


def test_the_secret_is_encrypted_at_rest_with_a_key_beside_auth_db(users, clock):
    import os
    import stat

    c, secret, codes = _member_with_totp(users, clock)
    raw = users.db.read_bytes()
    assert secret not in raw and twostep.secret_text(secret).encode() not in raw
    key_file = users.db.with_name("auth.key")
    assert key_file.exists() and len(key_file.read_bytes()) == 32
    if os.name == "posix":
        assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
    row = users.store().get_totp(users.store().find_user("mia")["id"])
    box = twostep.box_for(users.settings)
    assert box.open(bytes(row["secret"]), twostep.totp_context(row["user_id"])) == secret
    assert box.open(bytes(row["secret"]), twostep.totp_context(row["user_id"] + 1)) is None, "bound to its account"
    twostep.reset_for_tests()
    key_file.write_bytes(secrets.token_bytes(32))
    assert twostep.box_for(users.settings).open(bytes(row["secret"]), twostep.totp_context(row["user_id"])) is None


def test_a_damaged_key_file_is_refused_never_replaced(users, tmp_path):
    key_file = tmp_path / "damaged.key"
    key_file.write_bytes(b"short")
    with pytest.raises(twostep.KeyUnavailable):
        twostep.SecretBox(key_file).seal(b"x", "c")
    assert key_file.read_bytes() == b"short"


def test_recovery_codes_are_stored_hashed_and_each_works_once(users, clock):
    c, secret, codes = _member_with_totp(users, clock)
    raw = users.db.read_bytes()
    for code in codes:
        assert code.encode() not in raw and code.replace("-", "").encode() not in raw
    assert twostep.recovery_hash(codes[0]).encode() in raw
    signing_in, _ = _password_step(users)
    used = signing_in.post("/api/auth/second-step", json={"recovery_code": codes[0].upper().replace("-", " ")})
    assert used.status_code == 200 and used.json()["user"]["username"] == "mia"
    assert used.json()["recovery_codes_left"] == 9
    again, _ = _password_step(users)
    refused = again.post("/api/auth/second-step", json={"recovery_code": codes[0]})
    assert refused.status_code == 401 and refused.json()["error"]["code"] == "wrong_code"


def test_new_recovery_codes_need_the_password_and_replace_the_old(users, clock):
    c, secret, codes = _member_with_totp(users, clock)
    wrong = c.post("/api/auth/two-step/recovery-codes", json={"password": "not the password"})
    assert wrong.status_code == 403 and wrong.json()["error"]["code"] == "wrong_password"
    asked = c.post("/api/auth/two-step/recovery-codes", json={"password": MEMBER_PASSWORD})
    assert asked.status_code == 403 and asked.json()["error"]["code"] == "second_step_required", \
        "the password alone doesn't make codes that turn it off"
    fresh = c.post("/api/auth/two-step/recovery-codes", json={**PW, "code": _code(secret, clock)}).json()[
        "recovery_codes"]
    assert len(fresh) == 10 and not set(fresh) & set(codes)
    signing_in, _ = _password_step(users)
    assert signing_in.post("/api/auth/second-step", json={"recovery_code": codes[1]}).status_code == 401
    assert signing_in.post("/api/auth/second-step", json={"recovery_code": fresh[1]}).status_code == 200


# ── Signing in ───────────────────────────────────────────────────────────────


def test_the_password_step_gives_a_short_lived_httponly_cookie_and_no_session(users, clock):
    _member_with_totp(users, clock)
    c, first = _password_step(users)
    assert first.json()["methods"] == ["totp", "recovery"]
    cookies = [value for name, value in first.headers.multi_items() if name == "set-cookie"]
    assert len(cookies) == 1 and cookies[0].startswith(f"{twostep.PENDING_COOKIE}=")
    for flag in ("Max-Age=300", "Path=/", "Secure", "HttpOnly", "SameSite=Strict"):
        assert flag in cookies[0]
    assert accounts.SESSION_COOKIE not in first.headers.get("set-cookie", "")
    assert first.headers["cache-control"] == "no-store"


def test_the_pending_sign_in_alone_opens_no_route_and_no_websocket(users, clock):
    _member_with_totp(users, clock)
    c, _ = _password_step(users)
    assert c.cookies.get(twostep.PENDING_COOKIE)
    assert c.get("/api/auth/me").json() == {"user": None}
    for method, path in [("GET", "/api/history"), ("GET", "/api/auth/sessions"), ("POST", "/api/auth/tokens"),
                         ("POST", "/api/auth/ws-ticket"), ("GET", "/api/auth/two-step"),
                         ("POST", "/api/auth/reauth"), ("POST", "/api/auth/passkeys/assert-options")]:
        assert c.request(method, path, json={"name": "x", "password": MEMBER_PASSWORD}).status_code == 401, path
    # The pending cookie's value as a session cookie is no session either.
    as_session = users.client(cookies={accounts.SESSION_COOKIE: c.cookies.get(twostep.PENDING_COOKIE)})
    assert as_session.get("/api/history").status_code == 401
    with c.websocket_connect(_LIVE) as ws:
        assert ws.receive() == {"type": "websocket.close", "code": 4001, "reason": "Sign in to continue"}
    assert users.opened == []


def test_a_code_signs_in_once_and_the_same_code_never_again(users, clock):
    _, secret, _ = _member_with_totp(users, clock)
    c, _ = _password_step(users)
    code = _code(secret, clock)
    signed_in = c.post("/api/auth/second-step", json={"code": code})
    assert signed_in.status_code == 200 and signed_in.json()["user"]["username"] == "mia"
    assert "Max-Age=0" in [v for n, v in signed_in.headers.multi_items()
                           if n == "set-cookie" and v.startswith(twostep.PENDING_COOKIE)][0]
    assert c.get("/api/auth/tokens").status_code == 200
    again, _ = _password_step(users)
    reused = again.post("/api/auth/second-step", json={"code": code})
    assert reused.status_code == 401 and reused.json()["error"]["code"] == "code_used"
    clock.t -= 30
    older = again.post("/api/auth/second-step", json={"code": twostep.totp(secret, clock.t)})
    assert older.json()["error"]["code"] == "code_used", "nor an earlier one"


def test_the_pending_sign_in_works_once(users, clock):
    _, secret, _ = _member_with_totp(users, clock)
    c, _ = _password_step(users)
    pending = c.cookies.get(twostep.PENDING_COOKIE)
    assert c.post("/api/auth/second-step", json={"code": _code(secret, clock)}).status_code == 200
    replay = users.client(cookies={twostep.PENDING_COOKIE: pending})
    refused = replay.post("/api/auth/second-step", json={"code": _code(secret, clock)})
    assert refused.status_code == 401 and refused.json()["error"]["code"] == "second_step_expired"


def test_the_pending_sign_in_ends_after_five_minutes(users, clock, monkeypatch):
    _, secret, _ = _member_with_totp(users, clock)
    now = [5000.0]
    monkeypatch.setattr(twostep, "time", SimpleNamespace(monotonic=lambda: now[0], time=time.time))
    c, _ = _password_step(users)
    now[0] += twostep.PENDING_TTL_S + 1
    late = c.post("/api/auth/second-step", json={"code": _code(secret, clock)})
    assert late.status_code == 401 and late.json()["error"]["code"] == "second_step_expired"
    assert "Max-Age=0" in late.headers["set-cookie"]


def test_a_few_wrong_codes_end_the_pending_sign_in(users, clock, monkeypatch):
    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 0)
    monkeypatch.setattr(twostep.code_delay, "free", 100)
    _, secret, _ = _member_with_totp(users, clock)
    c, _ = _password_step(users)
    answers = [c.post("/api/auth/second-step", json={"code": "123456"}).json()["error"]["code"]
               for _ in range(twostep.PENDING_TRIES)]
    assert answers == ["wrong_code"] * (twostep.PENDING_TRIES - 1) + ["second_step_expired"]
    assert c.post("/api/auth/second-step", json={"code": _code(secret, clock)}).status_code == 401


def test_wrong_codes_are_delayed_per_address_and_name_and_never_keep_the_account_out(users, clock, monkeypatch):
    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 0)
    now = [1000.0]
    monkeypatch.setattr(accounts, "time", SimpleNamespace(monotonic=lambda: now[0], time=time.time))
    _, secret, _ = _member_with_totp(users, clock)
    guesser, _ = _password_step(users, client=("192.168.1.66", 50000))
    codes = [guesser.post("/api/auth/second-step", json={"code": "123456"}).status_code for _ in range(3)]
    assert codes == [401] * 3
    held = guesser.post("/api/auth/second-step", json={"code": _code(secret, clock)})
    assert held.status_code == 429 and held.json()["error"]["code"] == "login_delayed"
    assert "wrong codes" in held.json()["error"]["message"]
    # The same person elsewhere signs in: the delay holds up only that address.
    owner, _ = _password_step(users, client=("192.168.1.20", 50000))
    assert owner.post("/api/auth/second-step", json={"code": _code(secret, clock)}).status_code == 200
    now[0] += 2
    assert guesser.post("/api/auth/second-step", json={"code": _code(secret, clock)}).status_code == 200, \
        "the wait didn't use up the pending sign-in"


def test_wrong_codes_reach_the_address_lockout(users, clock, monkeypatch):
    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 2)
    _member_with_totp(users, clock)
    c, _ = _password_step(users)
    assert [c.post("/api/auth/second-step", json={"code": "123456"}).status_code for _ in range(2)] == [401, 401]
    locked = c.post("/api/auth/second-step", json={"code": "123456"})
    assert locked.status_code == 429 and locked.json()["error"]["code"] == "auth_locked"


def test_a_wrong_password_never_reaches_the_second_step(users, clock):
    _member_with_totp(users, clock)
    c = users.client()
    wrong = c.post("/api/auth/login", json={"username": "mia", "password": "not the password"})
    assert wrong.status_code == 401 and wrong.json()["error"]["code"] == "invalid_credentials"
    assert "set-cookie" not in wrong.headers


def test_the_second_step_from_another_page_is_refused(users, clock):
    _, secret, _ = _member_with_totp(users, clock)
    c, _ = _password_step(users)
    foreign = c.post("/api/auth/second-step", json={"code": _code(secret, clock)},
                     headers={"origin": "https://evil.example"})
    assert foreign.status_code == 403
    none = c.post("/api/auth/second-step", json={"code": _code(secret, clock)}, headers={"origin": ""})
    assert none.status_code == 403 and none.json()["error"]["code"] == "cross_site"


def test_a_disabled_account_or_an_admin_reset_ends_its_pending_sign_in(users, clock):
    _, secret, _ = _member_with_totp(users, clock)
    c, _ = _password_step(users)
    users.store().update_user(users.store().find_user("mia")["id"], disabled=1)
    assert c.post("/api/auth/second-step", json={"code": _code(secret, clock)}).json()["error"]["code"] == \
        "second_step_expired"


# ── The password again, tokens, turning it off ──────────────────────────────


def test_a_fresh_sign_in_also_needs_the_second_step(users, clock):
    c, secret, _ = _member_with_totp(users, clock)
    users.store()._run("UPDATE sessions SET authenticated_at = ?", (time.time() - 16 * 60,))
    assert c.post("/api/auth/tokens", json={"name": "script"}).json()["error"]["code"] == "reauth_required"
    asked = c.post("/api/auth/reauth", json={"password": MEMBER_PASSWORD})
    assert asked.status_code == 403 and asked.json()["error"]["code"] == "second_step_required"
    assert asked.json()["error"]["methods"] == ["totp", "recovery"]
    assert c.post("/api/auth/tokens", json={"name": "script"}).json()["error"]["code"] == "reauth_required", \
        "the password alone is no fresh sign-in"
    wrong = c.post("/api/auth/reauth", json={"password": MEMBER_PASSWORD, "code": "123456"})
    assert wrong.status_code == 403 and wrong.json()["error"]["code"] == "wrong_code"
    assert c.post("/api/auth/reauth", json={"password": MEMBER_PASSWORD, "code": _code(secret, clock)}).json() == \
        {"ok": True}
    assert c.post("/api/auth/tokens", json={"name": "script"}).status_code == 201


def test_a_password_change_is_no_fresh_sign_in_with_two_step_on(users, clock):
    c, secret, _ = _member_with_totp(users, clock)
    users.store()._run("UPDATE sessions SET authenticated_at = ?", (time.time() - 16 * 60,))
    changed = c.post("/api/auth/password", json={"current": MEMBER_PASSWORD, "new": "another good password"})
    assert changed.status_code == 200 and changed.json()["reauth_required"] is True
    assert c.post("/api/auth/tokens", json={"name": "script"}).json()["error"]["code"] == "reauth_required"


def test_api_tokens_skip_the_second_step(users, clock):
    users.add_user("mia", MEMBER_PASSWORD)
    c = users.sign_in("mia", MEMBER_PASSWORD)
    before = c.post("/api/auth/tokens", json={"name": "before"}).json()["token"]
    secret, _ = _turn_on_totp(c, clock, MEMBER_PASSWORD)
    after = c.post("/api/auth/tokens", json={"name": "after"}).json()["token"]
    for token in (before, after):
        script = users.client(headers={**ORIGIN, "Authorization": f"Bearer {token}"})
        assert script.get("/api/auth/tokens").status_code == 200
        with script.websocket_connect(_LIVE) as ws:
            assert ws.receive_text() == "hello mia"
    assert c.get("/api/auth/two-step").json()["enabled"] is True


def test_turning_it_off_needs_the_password_and_a_second_step(users, clock):
    c, secret, codes = _member_with_totp(users, clock)
    wrong_password = c.post("/api/auth/two-step/off", json={"password": "not the password", "code": "123456"})
    assert wrong_password.json()["error"]["code"] == "wrong_password"
    no_proof = c.post("/api/auth/two-step/off", json={"password": MEMBER_PASSWORD})
    assert no_proof.status_code == 403 and no_proof.json()["error"]["code"] == "second_step_required"
    wrong = c.post("/api/auth/two-step/off", json={"password": MEMBER_PASSWORD, "code": "123456"})
    assert wrong.status_code == 403 and wrong.json()["error"]["code"] == "wrong_code"
    assert c.get("/api/auth/two-step").json()["enabled"] is True
    off = c.post("/api/auth/two-step/off", json={"password": MEMBER_PASSWORD, "recovery_code": codes[0]})
    assert off.status_code == 200 and off.json()["enabled"] is False and off.json()["recovery_codes_left"] == 0
    signed_in = users.client().post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD})
    assert signed_in.json()["user"]["username"] == "mia", "the password alone again"


def test_an_admin_resets_anothers_two_step_sign_in_which_signs_it_out_and_keeps_its_tokens(users, clock):
    users.add_user("boss", ADMIN_PASSWORD, "admin")
    admin = users.sign_in("boss", ADMIN_PASSWORD)
    mia_client, secret, _ = _member_with_totp(users, clock)
    token = mia_client.post("/api/auth/tokens", json={"name": "script"}).json()["token"]
    mia = users.store().find_user("mia")
    users.add_user("kim", "kim password here")
    member = users.sign_in("kim", "kim password here")
    assert member.delete(f"/api/auth/users/{mia['id']}/two-step").json()["error"]["code"] == "admin_required"
    users.store()._run("UPDATE sessions SET authenticated_at = ? WHERE user_id = ?",
                       (time.time() - 16 * 60, users.store().find_user("boss")["id"]))
    assert admin.delete(f"/api/auth/users/{mia['id']}/two-step").json()["error"]["code"] == "reauth_required"
    admin.post("/api/auth/reauth", json={"password": ADMIN_PASSWORD})
    assert {u["username"]: u["two_step"] for u in admin.get("/api/auth/users").json()["users"]} == {
        "admin": False, "boss": False, "kim": False, "mia": True}
    assert users.store().list_devices(mia["id"])
    assert admin.delete(f"/api/auth/users/{mia['id']}/two-step").status_code == 204
    assert mia_client.get("/api/auth/tokens").status_code == 401, "signed out everywhere"
    assert users.store().list_devices(mia["id"]) == [], "and its known browsers are forgotten"
    assert not users.store().has_two_step(mia["id"]) and users.store().count_recovery_codes(mia["id"]) == 0
    assert [e["event"] for e in users.store().events(5)][0] == "two_step_reset"
    script = users.client(headers={**ORIGIN, "Authorization": f"Bearer {token}"})
    assert script.get("/api/auth/tokens").status_code == 200, "its API tokens keep working"
    own = admin.delete(f"/api/auth/users/{users.store().find_user('boss')['id']}/two-step")
    assert own.status_code == 409 and own.json()["error"]["code"] == "own_account"


def test_an_admin_token_cannot_reset_two_step_sign_in(users, clock):
    users.add_user("boss", ADMIN_PASSWORD, "admin")
    admin = users.sign_in("boss", ADMIN_PASSWORD)
    token = admin.post("/api/auth/tokens", json={"name": "admin script"}).json()["token"]
    _member_with_totp(users, clock)
    script = users.client(headers={**ORIGIN, "Authorization": f"Bearer {token}"})
    mia = users.store().find_user("mia")
    assert script.delete(f"/api/auth/users/{mia['id']}/two-step").json()["error"]["code"] == "session_required"
    assert users.store().has_two_step(mia["id"])


# ── Passkeys ─────────────────────────────────────────────────────────────────


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


class SoftKey:
    """A software authenticator: what navigator.credentials.create() and .get() answer, ES256 with "none"
    attestation. ``counter=False`` keeps the signature count at 0, as many passkeys do."""

    def __init__(self, counter: bool = True) -> None:
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.credential_id = secrets.token_bytes(16)
        self.counter = counter
        self.count = 0

    def _cose(self) -> bytes:
        numbers = self.key.public_key().public_numbers()
        return cbor2.dumps({1: 2, 3: -7, -1: 1, -2: numbers.x.to_bytes(32, "big"), -3: numbers.y.to_bytes(32, "big")})

    def create(self, options: dict, origin: str = SITE, rp_id: str | None = None) -> dict:
        client = json.dumps({"type": "webauthn.create", "challenge": options["challenge"], "origin": origin,
                             "crossOrigin": False}).encode()
        rp = rp_id or options["rp"]["id"]
        auth = (hashlib.sha256(rp.encode()).digest() + bytes([0x41]) + (0).to_bytes(4, "big") + bytes(16)
                + len(self.credential_id).to_bytes(2, "big") + self.credential_id + self._cose())
        attestation = cbor2.dumps({"fmt": "none", "attStmt": {}, "authData": auth})
        return {"id": _b64(self.credential_id), "rawId": _b64(self.credential_id), "type": "public-key",
                "response": {"clientDataJSON": _b64(client), "attestationObject": _b64(attestation),
                             "transports": ["usb"]}}

    def get(self, options: dict, origin: str = SITE, rp_id: str | None = None) -> dict:
        if self.counter:
            self.count += 1
        client = json.dumps({"type": "webauthn.get", "challenge": options["challenge"], "origin": origin,
                             "crossOrigin": False}).encode()
        auth = hashlib.sha256((rp_id or options["rpId"]).encode()).digest() + bytes([0x01]) + \
            self.count.to_bytes(4, "big")
        signature = self.key.sign(auth + hashlib.sha256(client).digest(), ec.ECDSA(hashes.SHA256()))
        return {"id": _b64(self.credential_id), "rawId": _b64(self.credential_id), "type": "public-key",
                "response": {"clientDataJSON": _b64(client), "authenticatorData": _b64(auth),
                             "signature": _b64(signature)}}


@pytest.fixture
def site(users, monkeypatch):
    """The server by a host name with a certificate: where passkeys work."""
    monkeypatch.setattr(users.settings, "os_allowed_hosts", HOST)

    def client(**kwargs):
        kwargs.setdefault("base_url", SITE)
        kwargs.setdefault("headers", {"origin": SITE})
        return users.client(**kwargs)

    def sign_in(name: str, password: str):
        c = client()
        assert c.post("/api/auth/login", json={"username": name, "password": password}).status_code == 200
        return c

    return SimpleNamespace(client=client, sign_in=sign_in)


def _add_passkey(c, key: SoftKey, name: str = "YubiKey", proof: dict | None = None) -> dict:
    """Add ``key`` with ``proof`` (the password, and a second step once two-step sign-in is on; None: neither)."""
    options = c.post("/api/auth/passkeys/register-options", json=proof or {}).json()
    added = c.post("/api/auth/passkeys", json={"name": name, "passkey": key.create(options)})
    assert added.status_code == 201, added.text
    return added.json()


def test_a_passkey_turns_two_step_sign_in_on_and_signs_in_as_the_second_step(users, site):
    users.add_user("mia", MEMBER_PASSWORD)
    c = site.sign_in("mia", MEMBER_PASSWORD)
    options = c.post("/api/auth/passkeys/register-options", json=PW).json()
    assert options["rp"] == {"id": HOST, "name": "Open Speech"}
    assert options["authenticatorSelection"]["userVerification"] == "discouraged"
    key = SoftKey()
    added = c.post("/api/auth/passkeys", json={"name": "YubiKey", "passkey": key.create(options)}).json()
    assert added["enabled"] is True and len(added["recovery_codes"]) == 10
    assert added["passkey"]["name"] == "YubiKey" and added["passkey"]["here"] is True
    signing_in = site.client()
    first = signing_in.post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD}).json()
    assert first["methods"] == ["passkey", "recovery"]
    asked = signing_in.post("/api/auth/second-step/passkey-options").json()
    assert asked["rpId"] == HOST and asked["allowCredentials"][0]["id"] == _b64(key.credential_id)
    done = signing_in.post("/api/auth/second-step", json={"passkey": key.get(asked)})
    assert done.status_code == 200 and done.json()["user"]["username"] == "mia"
    row = users.store().list_passkeys(users.store().find_user("mia")["id"])[0]
    assert row["sign_count"] == 1 and row["last_used_at"]


def test_a_passkey_challenge_works_once(users, site, clock):
    users.add_user("mia", MEMBER_PASSWORD)
    c = site.sign_in("mia", MEMBER_PASSWORD)
    key = SoftKey(counter=False)
    _add_passkey(c, key, proof=PW)
    users.store()._run("UPDATE sessions SET authenticated_at = ?", (time.time() - 16 * 60,))
    options = c.post("/api/auth/passkeys/assert-options").json()
    answer = key.get(options)
    proof = {"password": MEMBER_PASSWORD, "passkey": answer}
    assert c.post("/api/auth/reauth", json=proof).json() == {"ok": True}
    replayed = c.post("/api/auth/reauth", json=proof)
    assert replayed.status_code == 403 and replayed.json()["error"]["code"] == "passkey_expired"
    c.post("/api/auth/passkeys/assert-options")
    stale = c.post("/api/auth/reauth", json=proof)
    assert stale.status_code == 403 and stale.json()["error"]["code"] == "wrong_passkey", "another challenge"


def test_a_passkey_challenge_belongs_to_its_own_pending_sign_in(users, site):
    users.add_user("mia", MEMBER_PASSWORD)
    key = SoftKey(counter=False)
    _add_passkey(site.sign_in("mia", MEMBER_PASSWORD), key, proof=PW)
    first, second = site.client(), site.client()
    for c in (first, second):
        c.post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD})
    options = first.post("/api/auth/second-step/passkey-options").json()
    refused = second.post("/api/auth/second-step", json={"passkey": key.get(options)})
    assert refused.status_code == 401 and refused.json()["error"]["code"] == "passkey_expired"


def test_a_passkey_challenge_expires(users, site, monkeypatch):
    users.add_user("mia", MEMBER_PASSWORD)
    key = SoftKey()
    _add_passkey(site.sign_in("mia", MEMBER_PASSWORD), key, proof=PW)
    c = site.client()
    c.post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD})
    options = c.post("/api/auth/second-step/passkey-options").json()
    real = time.monotonic
    monkeypatch.setattr(twostep, "time", SimpleNamespace(
        monotonic=lambda: real() + twostep.CHALLENGE_TTL_S + 1, time=time.time))
    twostep.pending.ttl_s = 10_000  # the pending sign-in itself still runs
    try:
        late = c.post("/api/auth/second-step", json={"passkey": key.get(options)})
    finally:
        twostep.pending.ttl_s = twostep.PENDING_TTL_S
    assert late.json()["error"]["code"] in ("passkey_expired", "second_step_expired")
    assert late.status_code == 401


@pytest.mark.parametrize("wrong", ["origin", "rp_id"])
def test_a_passkey_for_another_origin_or_relying_party_is_refused(users, site, wrong):
    users.add_user("mia", MEMBER_PASSWORD)
    c = site.sign_in("mia", MEMBER_PASSWORD)
    other = {"origin": "https://evil.example"} if wrong == "origin" else {"rp_id": "evil.example"}
    options = c.post("/api/auth/passkeys/register-options", json=PW).json()
    refused = c.post("/api/auth/passkeys", json={"name": "k", "passkey": SoftKey().create(options, **other)})
    assert refused.status_code == 422 and refused.json()["error"]["code"] == "passkey_refused"
    key = SoftKey()
    _add_passkey(c, key, proof=PW)
    signing_in = site.client()
    signing_in.post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD})
    options = signing_in.post("/api/auth/second-step/passkey-options").json()
    wrong_answer = signing_in.post("/api/auth/second-step", json={"passkey": key.get(options, **other)})
    assert wrong_answer.status_code == 401 and wrong_answer.json()["error"]["code"] == "wrong_passkey"


def test_another_accounts_passkey_is_refused(users, site):
    for name in ("mia", "kim"):
        users.add_user(name, MEMBER_PASSWORD)
    kims_key, mias_key = SoftKey(), SoftKey()
    _add_passkey(site.sign_in("kim", MEMBER_PASSWORD), kims_key, proof=PW)
    _add_passkey(site.sign_in("mia", MEMBER_PASSWORD), mias_key, proof=PW)
    c = site.client()
    c.post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD})
    options = c.post("/api/auth/second-step/passkey-options").json()
    refused = c.post("/api/auth/second-step", json={"passkey": kims_key.get(options)})
    assert refused.json()["error"]["code"] == "wrong_passkey"


@pytest.mark.parametrize("host", ["192.168.1.5:18100", "127.0.0.1:8100"])
def test_passkeys_are_not_offered_on_an_ip_address(users, host):
    users.add_user("mia", MEMBER_PASSWORD)
    c = users.sign_in("mia", MEMBER_PASSWORD, base_url=f"https://{host}", headers={"origin": f"https://{host}"})
    status = c.get("/api/auth/two-step").json()
    assert status["passkeys_available"] is False and "IP address" in status["passkeys_note"]
    refused = c.post("/api/auth/passkeys/register-options", json=PW)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "passkey_unavailable"


def test_passkeys_need_https_except_on_localhost(users, monkeypatch):
    monkeypatch.setattr(users.settings, "os_allowed_hosts", HOST)
    rp = twostep.relying_party(_conn("plain.lan:8100", scheme="http"), users.settings)
    assert not rp.available and rp.problem == twostep.NOT_ON_HTTP
    local = twostep.relying_party(_conn("localhost:8100", scheme="http"), users.settings)
    assert (local.rp_id, local.origin) == ("localhost", "http://localhost:8100")
    default_port = twostep.relying_party(_conn(f"{HOST}:443"), users.settings)
    assert default_port.origin == SITE
    assert twostep.relying_party(_conn("[fd12::5]:18100"), users.settings).problem == twostep.NOT_ON_AN_ADDRESS


def _conn(host: str, scheme: str = "https", headers: dict | None = None):
    return SimpleNamespace(headers={"host": host, **(headers or {})}, scope={"scheme": scheme})


def test_forwarded_host_and_proto_count_only_with_trust_proxy(users, monkeypatch):
    monkeypatch.setattr(users.settings, "os_allowed_hosts", HOST)
    forwarded = {"x-forwarded-host": HOST, "x-forwarded-proto": "https"}
    untrusted = twostep.relying_party(_conn("192.168.1.5:8100", scheme="http", headers=forwarded), users.settings)
    assert not untrusted.available
    monkeypatch.setattr(users.settings, "os_trust_proxy", True)
    trusted = twostep.relying_party(_conn("192.168.1.5:8100", scheme="http", headers=forwarded), users.settings)
    assert (trusted.rp_id, trusted.origin) == (HOST, SITE)


def test_the_forwarded_host_is_the_one_the_trusted_proxy_added_and_one_the_server_serves(users, monkeypatch):
    monkeypatch.setattr(users.settings, "os_trust_proxy", True)
    monkeypatch.setattr(users.settings, "os_allowed_hosts", HOST)
    headers = {"x-forwarded-host": f"evil.example, {HOST}", "x-forwarded-proto": "https"}
    rp = twostep.relying_party(_conn("open-speech:8100", scheme="http", headers=headers), users.settings)
    assert (rp.rp_id, rp.origin) == (HOST, SITE), "the entry the nearest proxy added, not the client's"
    monkeypatch.setattr(users.settings, "os_trusted_proxy_hops", 2)
    two_hops = twostep.relying_party(_conn("open-speech:8100", scheme="http", headers=headers), users.settings)
    assert not two_hops.available and two_hops.problem == twostep.NOT_THIS_SERVER, "evil.example isn't served"
    monkeypatch.setattr(users.settings, "os_allowed_hosts", "")
    plain = twostep.relying_party(_conn(f"{HOST}:443"), users.settings)
    assert plain.problem == twostep.NOT_THIS_SERVER


def test_passkeys_from_another_host_are_named_but_not_offered(users, site, clock):
    users.add_user("mia", MEMBER_PASSWORD)
    _add_passkey(site.sign_in("mia", MEMBER_PASSWORD), SoftKey(), proof=PW)
    first = users.client(base_url="https://192.168.1.5:18100", headers={"origin": "https://192.168.1.5:18100"}).post(
        "/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD}).json()
    assert first["methods"] == ["recovery"] and "IP address" in first["passkey_note"]


def test_passkeys_are_renamed_and_deleted_but_never_the_only_second_step(users, site, clock):
    users.add_user("mia", MEMBER_PASSWORD)
    c = site.sign_in("mia", MEMBER_PASSWORD)
    blue = SoftKey()
    first = _add_passkey(c, blue, "Blue key", PW)["passkey"]
    renamed = c.patch(f"/api/auth/passkeys/{first['id']}", json={"name": "Black key"})
    assert renamed.json()["name"] == "Black key"
    only = c.delete(f"/api/auth/passkeys/{first['id']}")
    assert only.status_code == 409 and only.json()["error"]["code"] == "last_method"
    second = _add_passkey(c, SoftKey(), "Spare key", _passkey_proof(c, blue))
    assert second["recovery_codes"] is None, "recovery codes come once, when it is turned on"
    assert c.delete(f"/api/auth/passkeys/{first['id']}").status_code == 204
    assert [k["name"] for k in c.get("/api/auth/two-step").json()["passkeys"]] == ["Spare key"]


def test_the_same_authenticator_is_added_once(users, site):
    users.add_user("mia", MEMBER_PASSWORD)
    c = site.sign_in("mia", MEMBER_PASSWORD)
    key = SoftKey()
    _add_passkey(c, key, proof=PW)
    options = c.post("/api/auth/passkeys/register-options", json=_passkey_proof(c, key)).json()
    assert options["excludeCredentials"][0]["id"] == _b64(key.credential_id)
    again = c.post("/api/auth/passkeys", json={"name": "again", "passkey": key.create(options)})
    assert again.status_code == 409


def test_turning_off_with_a_passkey(users, site):
    users.add_user("mia", MEMBER_PASSWORD)
    c = site.sign_in("mia", MEMBER_PASSWORD)
    key = SoftKey()
    _add_passkey(c, key, proof=PW)
    options = c.post("/api/auth/passkeys/assert-options").json()
    off = c.post("/api/auth/two-step/off", json={"password": MEMBER_PASSWORD, "passkey": key.get(options)})
    assert off.status_code == 200 and off.json()["enabled"] is False and off.json()["passkeys"] == []


def _passkey_proof(c, key: SoftKey) -> dict:
    """The password and ``key`` as the second step, for this session."""
    return {**PW, "passkey": key.get(c.post("/api/auth/passkeys/assert-options").json())}


# ── Limits, passkeys and the key file ────────────────────────────────────────


def test_the_delay_never_overflows_and_ends_after_an_hour(users, monkeypatch):
    now = [50_000.0]
    monkeypatch.setattr(accounts, "time", SimpleNamespace(monotonic=lambda: now[0], time=time.time))
    users.add_user("mia", MEMBER_PASSWORD)
    for throttle in (accounts.login_throttle, accounts.name_throttle):
        for _ in range(throttle.free + 2000):
            throttle.record_failure("mia")
        assert throttle.retry_after("mia") <= throttle.max_delay_s
    now[0] += 3 * 3600
    assert accounts.name_throttle.retry_after("mia") is None
    assert "mia" not in accounts.name_throttle._failures, "an hour without a failure forgets the name"
    c = users.client(raise_server_exceptions=False)
    assert c.post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD}).status_code == 200


def test_ten_wrong_authenticator_codes_in_an_hour_lock_the_codes_from_every_address(users, clock, monkeypatch, caplog):
    import logging

    import src.auth.limits as limits

    now = [7000.0]
    monkeypatch.setattr(limits, "time", SimpleNamespace(monotonic=lambda: now[0], time=time.time))
    _, secret, codes = _member_with_totp(users, clock)
    for n in range(twostep.TOTP_CEILING):
        guesser, _ = _password_step(users, client=(f"10.0.{n}.9", 4000))
        assert guesser.post("/api/auth/second-step", json={"code": "123456"}).json()["error"]["code"] == "wrong_code"
    owner, _ = _password_step(users, client=("192.168.1.20", 5))
    with caplog.at_level(logging.WARNING):
        held = owner.post("/api/auth/second-step", json={"code": _code(secret, clock)})
    assert held.status_code == 429 and held.json()["error"]["code"] == "totp_locked"
    assert int(held.headers["Retry-After"]) > 3000
    assert "wrong authenticator codes for mia" in caplog.text
    assert "totp_locked" in [e["event"] for e in users.store().events(20)]
    assert owner.post("/api/auth/second-step", json={"recovery_code": codes[0]}).status_code == 200, \
        "a recovery code still works, on the same pending sign-in"
    now[0] += twostep.TOTP_LOCK_S + 1
    later, _ = _password_step(users)
    assert later.post("/api/auth/second-step", json={"code": _code(secret, clock)}).status_code == 200


def test_names_no_account_can_have_never_wait_and_codes_count_apart_from_passwords(users, clock, monkeypatch):
    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 0)
    _, secret, _ = _member_with_totp(users, clock)
    stranger = users.client(client=("10.7.7.7", 1))
    for _ in range(accounts.NAME_CEILING + 1):
        stranger.post("/api/auth/login", json={"username": "two-step:mia", "password": "x"})
        accounts.login_throttle.clear()  # as from many addresses
    assert accounts.name_throttle.retry_after("two-step:mia") is None
    guesser, _ = _password_step(users, client=("10.8.8.8", 1))
    for _ in range(4):
        guesser.post("/api/auth/second-step", json={"code": "123456"})
    assert guesser.post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD}).status_code == 200, \
        "wrong codes don't hold up the password"
    owner, _ = _password_step(users, client=("192.168.1.20", 5))
    assert owner.post("/api/auth/second-step", json={"code": _code(secret, clock)}).status_code == 200


def test_with_two_step_on_adding_a_passkey_or_an_app_needs_a_second_step(users, site, clock):
    users.add_user("mia", MEMBER_PASSWORD)
    c = site.sign_in("mia", MEMBER_PASSWORD)
    key = SoftKey()
    _add_passkey(c, key, proof=PW)
    for path in ("/api/auth/passkeys/register-options", "/api/auth/two-step/totp"):
        asked = c.post(path, json=PW)
        assert asked.status_code == 403 and asked.json()["error"]["code"] == "second_step_required", path
    wrong = c.post("/api/auth/passkeys/register-options", json={"password": "not the password"})
    assert wrong.json()["error"]["code"] == "wrong_password"
    started = c.post("/api/auth/two-step/totp", json=_passkey_proof(c, key))
    assert started.status_code == 200 and started.json()["secret"]


def test_adding_or_deleting_a_passkey_needs_a_recent_sign_in(users, site):
    users.add_user("mia", MEMBER_PASSWORD)
    c = site.sign_in("mia", MEMBER_PASSWORD)
    first = SoftKey()
    _add_passkey(c, first, proof=PW)
    options = c.post("/api/auth/passkeys/register-options", json=_passkey_proof(c, first)).json()
    users.store()._run("UPDATE sessions SET authenticated_at = ?", (time.time() - 16 * 60,))
    late = c.post("/api/auth/passkeys", json={"name": "late", "passkey": SoftKey().create(options)})
    assert late.status_code == 403 and late.json()["error"]["code"] == "reauth_required"
    passkey_id = c.get("/api/auth/two-step").json()["passkeys"][0]["id"]
    assert c.delete(f"/api/auth/passkeys/{passkey_id}").json()["error"]["code"] == "reauth_required"


def test_a_passkey_made_for_another_host_is_refused(users, site, monkeypatch):
    monkeypatch.setattr(users.settings, "os_allowed_hosts", f"{HOST},other.example.com")
    users.add_user("mia", MEMBER_PASSWORD)
    c = site.sign_in("mia", MEMBER_PASSWORD)
    options = c.post("/api/auth/passkeys/register-options", json=PW).json()
    made = SoftKey().create(options)
    elsewhere = c.post("/api/auth/passkeys", json={"name": "k", "passkey": made},
                       headers={"host": "other.example.com", "origin": "https://other.example.com"})
    assert elsewhere.status_code == 409 and elsewhere.json()["error"]["code"] == "passkey_expired"


def test_a_password_change_ends_the_pending_sign_ins(users, clock):
    users.add_user("boss", ADMIN_PASSWORD, "admin")
    admin = users.sign_in("boss", ADMIN_PASSWORD)
    owner, secret, _ = _member_with_totp(users, clock)
    attacker, _ = _password_step(users, client=("10.9.9.9", 4000))
    assert owner.post("/api/auth/password", json={"current": MEMBER_PASSWORD, "new": "a brand new password"}
                      ).status_code == 200
    assert attacker.post("/api/auth/second-step", json={"code": _code(secret, clock)}).json()["error"]["code"] == \
        "second_step_expired"
    attacker, _ = _password_step(users, password="a brand new password", client=("10.9.9.9", 4000))
    mia = users.store().find_user("mia")
    assert admin.patch(f"/api/auth/users/{mia['id']}", json={"password": "temporary password 1"}).status_code == 200
    assert attacker.post("/api/auth/second-step", json={"code": _code(secret, clock)}).json()["error"]["code"] == \
        "second_step_expired"


def test_an_admin_reset_ends_the_pending_sign_in(users, clock):
    users.add_user("boss", ADMIN_PASSWORD, "admin")
    admin = users.sign_in("boss", ADMIN_PASSWORD)
    _, secret, _ = _member_with_totp(users, clock)
    c, _ = _password_step(users)
    pending = c.cookies.get(twostep.PENDING_COOKIE)
    assert admin.delete(f"/api/auth/users/{users.store().find_user('mia')['id']}/two-step").status_code == 204
    assert twostep.pending.peek(pending) is None


def test_one_account_keeps_a_few_pending_sign_ins_and_never_pushes_out_anothers():
    table = twostep.PendingSignIns(max_entries=100)
    victim = table.create(1, "victim")
    flood = [table.create(2, "flooder") for _ in range(100)]
    assert table.peek(victim) is not None
    assert [table.peek(token) is not None for token in flood].count(True) == twostep.PENDING_PER_ACCOUNT
    assert table.peek(flood[-1]) is not None, "the newest stay"
    known = table.create(2, "flooder", known=True)
    others = [table.create(2, "flooder") for _ in range(twostep.PENDING_PER_ACCOUNT)]
    assert table.peek(known) is not None and all(table.peek(token) is not None for token in others)


def test_other_browsers_with_the_password_never_end_a_known_browsers_pending_sign_in(users, clock):
    owner, secret, _ = _member_with_totp(users, clock)
    assert owner.post("/api/auth/logout").status_code == 204
    assert owner.post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD}).json()[
        "second_step_required"] is True
    for _ in range(twostep.PENDING_PER_ACCOUNT + 1):
        _password_step(users)
    signed_in = owner.post("/api/auth/second-step", json={"code": _code(secret, clock)})
    assert signed_in.status_code == 200 and signed_in.json()["user"]["username"] == "mia"


def test_the_key_file_follows_its_setting_and_is_made_once(users, clock, tmp_path, monkeypatch):
    elsewhere = tmp_path / "keys" / "two-step.key"
    monkeypatch.setattr(users.settings, "os_auth_key_path", str(elsewhere))
    twostep.reset_for_tests()
    _member_with_totp(users, clock)
    assert elsewhere.exists() and not users.db.with_name("auth.key").exists()
    # A key another writer made between the look and the write is kept, not replaced.
    raced = tmp_path / "raced.key"
    raced.write_bytes(b"k" * 32)
    assert twostep.SecretBox._create(raced) == b"k" * 32 and raced.read_bytes() == b"k" * 32


@pytest.mark.parametrize(("mode", "owner", "refused"), [
    (0o100600, 1000, None), (0o100400, 1000, None), (0o100644, 1000, "mode 644"), (0o100620, 1000, "mode 620"),
    (0o100602, 1000, "mode 602"), (0o100600, 0, "belongs to user 0"),
])
def test_a_key_file_others_can_read_or_write_or_another_user_owns_is_refused(tmp_path, monkeypatch, mode, owner,
                                                                             refused):
    key_file = tmp_path / "open.key"
    key_file.write_bytes(b"k" * 32)
    monkeypatch.setattr(twostep, "POSIX", True)
    monkeypatch.setattr(twostep.os, "geteuid", lambda: 1000, raising=False)
    monkeypatch.setattr(type(key_file), "stat", lambda self, **_: SimpleNamespace(st_mode=mode, st_uid=owner))
    box = twostep.SecretBox(key_file)
    if refused is None:
        assert box.open(box.seal(b"x", "c"), "c") == b"x"
        return
    with pytest.raises(twostep.KeyUnavailable, match=refused):
        box.seal(b"x", "c")
    assert box.open(bytes([1]) + b"0" * 40, "c") is None
    assert key_file.read_bytes() == b"k" * 32, "never replaced"
    assert os.path.exists(key_file)


@pytest.mark.skipif(os.name != "posix", reason="file modes and owners are POSIX")
def test_on_posix_a_key_file_other_users_can_read_stops_authenticator_apps(users, clock, tmp_path, monkeypatch):
    key_file = tmp_path / "auth.key"
    monkeypatch.setattr(users.settings, "os_auth_key_path", str(key_file))
    twostep.reset_for_tests()
    c, secret, _ = _member_with_totp(users, clock)
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
    os.chmod(key_file, 0o644)
    twostep.reset_for_tests()
    c.post("/api/auth/logout")
    pending, _ = _password_step(users)
    refused = pending.post("/api/auth/second-step", json={"code": _code(secret, clock)})
    assert refused.status_code == 503 and refused.json()["error"]["code"] == "key_unavailable"
    os.chmod(key_file, 0o600)
    twostep.reset_for_tests()
    again, _ = _password_step(users)
    assert again.post("/api/auth/second-step", json={"code": _code(secret, clock)}).status_code == 200


def test_a_key_file_whose_write_fails_is_removed_so_the_next_try_makes_it(tmp_path, monkeypatch):
    key_file = tmp_path / "auth.key"
    real_fsync = twostep.os.fsync

    def full_disk(_fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(twostep.os, "fsync", full_disk)
    with pytest.raises(twostep.KeyUnavailable, match="No space left"):
        twostep.SecretBox(key_file).seal(b"x", "c")
    assert not key_file.exists(), "nothing half written stays"
    monkeypatch.setattr(twostep.os, "fsync", real_fsync)
    box = twostep.SecretBox(key_file)
    assert box.open(box.seal(b"x", "c"), "c") == b"x"
    assert len(key_file.read_bytes()) == 32


# ── Known devices, wrong-code notices and a refused key ───────────────────────


def test_a_known_device_still_takes_the_second_step(users, clock, monkeypatch):
    c, secret, _ = _member_with_totp(users, clock)
    assert c.cookies.get(accounts.DEVICE_COOKIE), "the browser that turned it on signed in before"
    c.post("/api/auth/logout")
    again = c.post("/api/auth/login", json={"username": "mia", "password": MEMBER_PASSWORD})
    assert again.json()["second_step_required"] is True and again.json()["user"] is None
    assert accounts.SESSION_COOKIE not in again.headers.get("set-cookie", "")


def test_after_ten_wrong_codes_the_next_sign_in_says_so_once(users, clock, monkeypatch):
    import src.auth.limits as limits

    now = [7000.0]
    monkeypatch.setattr(limits, "time", SimpleNamespace(monotonic=lambda: now[0], time=time.time))
    _, secret, codes = _member_with_totp(users, clock)
    for n in range(twostep.TOTP_CEILING):
        guesser, _ = _password_step(users, client=(f"10.0.{n}.9", 4000))
        guesser.post("/api/auth/second-step", json={"code": "123456"})
    owner, _ = _password_step(users, client=("192.168.1.20", 5))
    signed_in = owner.post("/api/auth/second-step", json={"recovery_code": codes[0]})
    assert signed_in.status_code == 200
    assert signed_in.json()["notices"] == [
        "Someone entered wrong two-step codes for this account; if it wasn't you, change your password."]
    later, _ = _password_step(users)
    assert "notices" not in later.post("/api/auth/second-step", json={"recovery_code": codes[1]}).json(), \
        "shown once"


def _refuse_the_key(monkeypatch) -> None:
    """The key file as a restored copy on a data folder mounted from Windows looks: mode 777, owned by root."""
    monkeypatch.setattr(twostep, "POSIX", True)
    monkeypatch.setattr(twostep.os, "geteuid", lambda: 1000, raising=False)
    monkeypatch.setattr(twostep.SecretBox, "_check_private", staticmethod(
        lambda path: (_ for _ in ()).throw(twostep.KeyUnavailable(f"{path} is refused: mode 777"))))
    with twostep._boxes_lock:
        twostep._boxes.clear()


def test_a_refused_key_answers_key_unavailable_and_never_counts_right_codes_as_wrong(users, clock, monkeypatch):
    """With auth.key refused, every right code used to be answered wrong_code and counted: ten of them locked the
    codes and the next sign-in said someone had entered wrong codes."""
    monkeypatch.setattr(users.settings, "os_auth_failure_limit", 2)
    _, secret, codes = _member_with_totp(users, clock)
    _refuse_the_key(monkeypatch)
    owner, _ = _password_step(users, client=("192.168.1.20", 5))
    for _ in range(twostep.TOTP_CEILING + 2):
        answer = owner.post("/api/auth/second-step", json={"code": _code(secret, clock)})
        assert answer.status_code == 503, answer.text
        assert answer.json()["error"] == {"code": "key_unavailable", "message": (
            "Two-step codes are unavailable right now; use a recovery code or a passkey. An admin sees why in the "
            "server log.")}
    mia = users.store().find_user("mia")
    assert twostep.totp_ceiling.retry_after(str(mia["id"])) is None
    assert "totp_locked" not in [e["event"] for e in users.store().events(50)]
    assert "second_step_failed" not in [e["event"] for e in users.store().events(50)]
    done = owner.post("/api/auth/second-step", json={"recovery_code": codes[0]})
    assert done.status_code == 200, "the same pending sign-in, no address limit reached"
    assert "notices" not in done.json()
    started = owner.post("/api/auth/two-step/totp", json={**PW, "recovery_code": codes[1]})
    assert started.status_code == 503 and started.json()["error"]["code"] == "key_unavailable", "app setup too"


def test_a_refused_key_stops_confirming_a_new_app_with_the_same_answer(users, clock, monkeypatch):
    users.add_user("mia", MEMBER_PASSWORD)
    c = users.sign_in("mia", MEMBER_PASSWORD)
    started = c.post("/api/auth/two-step/totp", json=PW)
    secret = _secret(started.json()["secret"])
    _refuse_the_key(monkeypatch)
    for _ in range(5):
        confirm = c.post("/api/auth/two-step/totp/confirm", json={"code": _code(secret, clock)})
        assert confirm.status_code == 503 and confirm.json()["error"]["code"] == "key_unavailable"
    assert twostep.code_delay.retry_after(accounts.throttle_key("testclient", "mia")) is None, "nothing counted"


def test_cbor2_is_held_at_the_version_webauthn_is_used_with():
    import tomllib
    from importlib.metadata import version

    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert "cbor2==6.1.5" in project["tool"]["uv"]["constraint-dependencies"], "a lock refresh can't move it"
    lock = (root / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "cbor2"\nversion = "6.1.5"' in lock
    assert "cbor2==6.1.5" in (root / "requirements.lock").read_text(encoding="utf-8")
    assert version("cbor2") == "6.1.5"


# ── The entrypoint's key step (src/auth/keyfix.py) ───────────────────────────


@pytest.fixture
def owner_changes(monkeypatch):
    """os.fchown and os.fchmod as they are on POSIX, recorded: (fd, uid, gid) and (fd, mode)."""
    from src.auth import keyfix

    made: list[tuple] = []
    monkeypatch.setattr(keyfix.os, "fchown", lambda fd, uid, gid: made.append(("chown", uid, gid)), raising=False)
    monkeypatch.setattr(keyfix.os, "fchmod", lambda fd, mode: made.append(("chmod", mode)), raising=False)
    return made


def test_the_key_step_gives_a_regular_key_to_the_server_user_with_mode_600(tmp_path, owner_changes):
    from src.auth import keyfix

    key = tmp_path / "auth.key"
    key.write_bytes(b"k" * 32)
    said = keyfix.fix_key_file(key, 1000, 1000)
    assert owner_changes == [("chown", 1000, 1000), ("chmod", 0o600)]
    assert said.startswith(f"[entrypoint] Fixing ownership: {key}")
    assert key.read_bytes() == b"k" * 32
    assert keyfix.fix_key_file(tmp_path / "missing.key", 1000, 1000) == ""


def test_the_key_step_leaves_a_hard_linked_key_alone(tmp_path, owner_changes):
    from src.auth import keyfix

    target = tmp_path / "shadow"
    target.write_bytes(b"root's")
    os.link(target, tmp_path / "auth.key")
    said = keyfix.fix_key_file(tmp_path / "auth.key", 1000, 1000)
    assert owner_changes == [] and "2 hard links" in said


def test_the_key_step_leaves_a_symbolic_link_alone_also_one_put_there_meanwhile(tmp_path, owner_changes, monkeypatch):
    """chown and chmod in the shell followed a link at the key's path: ln -s /etc/shadow data/auth.key gave the
    server's user /etc/shadow at the next start."""
    import errno

    from src.auth import keyfix

    key = tmp_path / "auth.key"
    key.write_bytes(b"k" * 32)
    real_lstat = os.lstat
    monkeypatch.setattr(keyfix.os, "lstat", lambda p: SimpleNamespace(st_mode=stat.S_IFLNK | 0o777)
                        if Path(p) == key else real_lstat(p))
    assert "is a symbolic link" in keyfix.fix_key_file(key, 1000, 1000)
    monkeypatch.setattr(keyfix.os, "lstat", real_lstat)
    real_open = os.open

    def link_meanwhile(path, flags, *args):
        if Path(path) == key and flags & getattr(os, "O_NOFOLLOW", 0x20000):
            raise OSError(errno.ELOOP, "Too many levels of symbolic links")
        return real_open(path, flags, *args)

    monkeypatch.setattr(keyfix.os, "O_NOFOLLOW", getattr(os, "O_NOFOLLOW", 0x20000), raising=False)
    monkeypatch.setattr(keyfix.os, "open", link_meanwhile)
    assert "can't open" in keyfix.fix_key_file(key, 1000, 1000)
    assert owner_changes == []


@pytest.mark.skipif(os.name != "posix", reason="symbolic links need a privilege on Windows")
def test_on_posix_a_real_symbolic_link_at_the_key_path_changes_nothing(tmp_path, owner_changes):
    from src.auth import keyfix

    target = tmp_path / "shadow"
    target.write_bytes(b"root's")
    os.chmod(target, 0o640)
    (tmp_path / "auth.key").symlink_to(target)
    assert "symbolic link" in keyfix.fix_key_file(tmp_path / "auth.key", 1000, 1000)
    assert owner_changes == [] and stat.S_IMODE(target.stat().st_mode) == 0o640


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes are POSIX")
def test_on_posix_a_named_pipe_at_the_key_path_is_left_alone_without_waiting(tmp_path, owner_changes):
    import threading

    from src.auth import keyfix

    os.mkfifo(tmp_path / "auth.key")
    answer: list[str] = []
    worker = threading.Thread(target=lambda: answer.append(keyfix.fix_key_file(tmp_path / "auth.key", 1000, 1000)),
                              daemon=True)
    worker.start()
    worker.join(timeout=5)
    assert not worker.is_alive(), "the start waited on the named pipe"
    assert "regular file" in answer[0] and owner_changes == []


def test_the_key_step_leaves_a_folder_alone_and_never_stops_the_start(tmp_path, owner_changes, monkeypatch, capsys):
    from src.auth import keyfix

    (tmp_path / "auth.key").mkdir()
    assert "Left the two-step key alone" in keyfix.fix_key_file(tmp_path / "auth.key", 1000, 1000)
    fifo = tmp_path / "fifo.key"
    fifo.write_bytes(b"")
    monkeypatch.setattr(keyfix.os, "fstat", lambda fd: SimpleNamespace(st_mode=stat.S_IFIFO | 0o666, st_nlink=1,
                                                                       st_uid=0, st_gid=0))
    assert "isn't a regular file" in keyfix.fix_key_file(fifo, 1000, 1000)
    monkeypatch.setitem(sys.modules, "pwd", None)   # no pwd module: logged, the start goes on
    assert keyfix.main() == 0
    assert "Didn't check the two-step key" in capsys.readouterr().out
    monkeypatch.setitem(sys.modules, "pwd", SimpleNamespace(getpwnam=lambda name: SimpleNamespace(pw_uid=1, pw_gid=1)))
    monkeypatch.setattr(keyfix, "key_path", lambda: (_ for _ in ()).throw(ValueError("a bad setting")))
    assert keyfix.main() == 0
    assert "Didn't check the two-step key: a bad setting" in capsys.readouterr().out
    assert owner_changes == []


@pytest.mark.parametrize(("env", "expected"), [
    ({"OS_AUTH_KEY_PATH": "/keys/two-step.key"}, "/keys/two-step.key"),
    ({"os_auth_key_path": "/keys/lower.key"}, "/keys/lower.key"),
    ({"OS_AUTH_KEY_PATH": "/keys/dir/"}, "/keys/dir"),
    ({"OS_AUTH_DB_PATH": "/data/accounts.db"}, "/data/accounts.key"),
    ({"OS_AUTH_DB_PATH": "/data/.auth"}, "/data/.auth.key"),
    ({"os_auth_db_path": "/data/auth"}, "/data/auth.key"),
    ({"OS_STUDIO_DB_PATH": "/srv/studio.db"}, "/srv/auth.key"),
    ({"OS_AUTH_KEY_PATH": "", "OS_STUDIO_DB_PATH": "/srv/studio.db"}, "/srv/auth.key"),
])
def test_the_key_step_finds_the_key_where_the_server_does(monkeypatch, env, expected):
    from src.auth import keyfix
    from src.config import Settings

    for name in ("OS_AUTH_KEY_PATH", "OS_AUTH_DB_PATH", "OS_STUDIO_DB_PATH"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert keyfix.key_path() == Path(Settings().auth_key_path) == Path(expected)


def test_the_key_step_imports_no_database_or_server_module():
    import subprocess

    code = ("import sys, src.auth.keyfix as k; k.key_path(); "
            "print(sorted(m for m in sys.modules if m.startswith('src.') or m in ('sqlite3', 'fastapi', 'torch')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=Path(__file__).resolve().parents[1]).stdout
    assert out.strip() == "['src.auth', 'src.auth.keyfix', 'src.config']", out
