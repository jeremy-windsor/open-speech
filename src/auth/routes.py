"""The account API under /api/auth: sign in and out, the password, sessions, API tokens, and the admin's user
management; two-step sign-in is in src/auth/twostep_routes.py. SecurityMiddleware has already checked each route's
policy (src/auth/policy.py)."""

from __future__ import annotations

import logging
import sqlite3
import time
from types import SimpleNamespace
from typing import Any, Callable, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src.auth import core as accounts
from src.auth import ownership, passwords, twostep
from src.auth.limits import HashBusy, hash_gate, sign_in_limits
from src.auth.store import printable
from src.auth.twostep_routes import ProofBody, TwoStep

logger = logging.getLogger(__name__)

WRONG_LOGIN = "Wrong user name or password."
# What a sign-in tells the account once (account_notices), by kind.
NOTICES = {
    "totp_locked": "Someone entered wrong two-step codes for this account; if it wasn't you, change your password.",
}


class LoginBody(BaseModel):
    username: str = Field(max_length=200)
    password: str = Field(max_length=1024)


class PasswordBody(BaseModel):
    current: str = Field(max_length=1024)
    new: str = Field(max_length=1024)


class NewUserBody(BaseModel):
    username: str = Field(max_length=200)
    password: str = Field(max_length=1024)
    role: Literal["admin", "member"] = "member"
    must_change_password: bool = True


class NewTokenBody(BaseModel):
    name: str = Field(max_length=200)
    expires_days: int | None = Field(None, ge=1, le=3650)


TOKEN_NAME_MAX = 60
TOKENS_PER_USER = 50


class UserChangeBody(BaseModel):
    role: Literal["admin", "member"] | None = None
    disabled: bool | None = None
    password: str | None = Field(None, max_length=1024)


def _fail(status: int, message: str, code: str, *, param: str | None = None,
          headers: dict[str, str] | None = None) -> JSONResponse:
    error: dict[str, Any] = {"message": message, "code": code}
    if param:
        error["param"] = param
    return JSONResponse(status_code=status, content={"error": error}, headers=headers)


def _http_error(status: int, message: str, code: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"message": message, "code": code})


def create_router(*, get_settings: Callable) -> APIRouter:
    # The middleware's helpers; imported here because src.middleware imports this module's package.
    from src.middleware import _from_own_page, client_ip, request_identity

    router = APIRouter()

    def store():
        return accounts.store_for(get_settings())

    def identity_of(request: Request) -> accounts.Identity:
        identity = request_identity(request)
        if identity is None:  # the middleware refuses these first
            raise _http_error(401, "Sign in to continue.", "login_required")
        return identity

    def session_identity(request: Request) -> accounts.Identity:
        identity = identity_of(request)
        if identity.via != "session" or identity.user_id is None:
            raise _http_error(400, "Only a signed-in account has a password and sessions.", "not_a_session")
        return identity

    def require_recent_sign_in(identity: accounts.Identity) -> None:
        """A sensitive action asks for the password again when it was last entered over REAUTH_AFTER_S ago."""
        if identity.via == "session" and time.time() - (identity.authenticated_at or 0) > accounts.REAUTH_AFTER_S:
            raise _http_error(403, "Enter your password again to do this.", "reauth_required")

    def require_browser_sign_in(identity: accounts.Identity) -> None:
        """Managing other accounts needs a signed-in browser and a recent password: an API token alone can't."""
        if identity.via != "session":
            raise _http_error(403, "Only a signed-in browser can do this, not an API token.", "session_required")
        require_recent_sign_in(identity)

    def record(event: str, request: Request, *, user_id: int | None = None, username: str = "") -> None:
        store().record_event(event, now=time.time(), user_id=user_id, username_tried=username,
                             ip=client_ip(request))

    def count_failure(request: Request, name: str) -> None:
        ip = client_ip(request)
        # Only a name an account can have waits: no other name can be made to collide with one.
        if accounts.USERNAME.fullmatch(name.strip()):
            accounts.login_throttle.record_failure(accounts.throttle_key(ip, name))
            if accounts.name_throttle.record_failure(name) == accounts.NAME_CEILING:
                logger.warning("%d failed sign-ins for %s within an hour, from any address; each try now waits a "
                               "few seconds.", accounts.NAME_CEILING, printable(repr(name[:64])))
        if sign_in_limits.record_failure(ip, name, get_settings().os_auth_failure_limit):
            logger.warning("Too many failed sign-ins from %s (last for %s); refusing them for a while.",
                           printable(ip), printable(repr(name[:64])))

    def count_success(request: Request, name: str) -> None:
        accounts.login_throttle.reset(accounts.throttle_key(client_ip(request), name))
        accounts.name_throttle.reset(name)
        sign_in_limits.record_success(client_ip(request), name, get_settings().os_auth_failure_limit)

    def delayed(request: Request, name: str, known: bool) -> JSONResponse | None:
        """The 429 while this address may not try this name (or any), or while the name waits: from this address,
        or past the ceiling from any, unless the browser is a ``known`` device of the account."""
        ip = client_ip(request)
        locked = sign_in_limits.retry_after(ip, name, get_settings().os_auth_failure_limit)
        if locked is not None:
            return _fail(429, "Too many failed sign-ins from this address. Try again later.", "auth_locked",
                         headers={"Retry-After": str(locked)})
        waits = [w for w in (accounts.login_throttle.retry_after(accounts.throttle_key(ip, name)),
                             None if known else accounts.name_throttle.retry_after(name)) if w is not None]
        if not waits:
            return None
        retry_after = max(waits)
        return _fail(429, f"Too many wrong passwords for this account. Try again in {retry_after} s.",
                     "login_delayed", headers={"Retry-After": str(retry_after)})

    def busy() -> JSONResponse:
        return _fail(503, "The server is busy checking other sign-ins. Try again in a moment.", "auth_busy",
                     headers={"Retry-After": "1"})

    async def hashed(fn, *args):
        """Run a password hash through the gate; HashBusy past its queue."""
        return await hash_gate.run(fn, *args)

    async def checked(request: Request, name: str, stored_hash: str | None, password: str, *, known: bool = False
                      ) -> tuple[bool, bool] | JSONResponse:
        """(matches, needs_rehash) for one password check, counted per address and name, or the 429/503 that
        refuses it. Only a few checks per address, and one per name, run at once, so a burst can't outrun the
        counts; the account's known devices take their turns apart from other browsers (no name has a "|")."""
        waiting = delayed(request, name, known)
        if waiting is not None:
            return waiting
        ip = client_ip(request)
        turn = f"{name}|known" if known else name
        if not sign_in_limits.enter(ip, turn):
            return _fail(429, "Another sign-in is being checked. Try again in a moment.", "auth_busy",
                         headers={"Retry-After": "1"})
        try:
            ok, rehash = await hashed(passwords.verify_password, stored_hash, password)
        except HashBusy:
            return busy()
        finally:
            sign_in_limits.leave(ip, turn)
        return ok, rehash

    def me_view(identity: accounts.Identity | None) -> dict[str, Any]:
        if identity is None:
            return {"user": None}
        reauth = identity.via == "session" and time.time() - (identity.authenticated_at or 0) > accounts.REAUTH_AFTER_S
        return {
            "user": {"id": identity.user_id, "username": identity.username, "role": identity.role},
            "via": identity.via,
            "must_change_password": identity.must_change_password,
            "reauth_required": reauth,
        }

    # ── Signing in and out ───────────────────────────────────────────────────

    @router.post("/api/auth/login")
    async def login(body: LoginBody, request: Request):
        """Same answer and the same work (one password hash) for an unknown user name and a wrong password."""
        settings = get_settings()
        if not accounts.is_secure_transport(request, settings):
            return _fail(403, "Signing in needs HTTPS (or this machine's own localhost address).",
                         "https_required")
        name = body.username.strip()
        auth_store = store()
        user = await run_in_threadpool(auth_store.find_user, name) if accounts.USERNAME.fullmatch(name) else None
        usable = user is not None and len(body.password) <= passwords.MAX_LENGTH
        known = user is not None and await run_in_threadpool(accounts.known_device, auth_store, request, user["id"])
        result = await checked(request, name, user["password_hash"] if usable else None, body.password, known=known)
        if isinstance(result, JSONResponse):
            return result
        ok, rehash = result
        if ok and user["disabled"]:
            ok = False
        if ok and user["default_password"]:
            problem = accounts.default_password_problem(request, settings, user)
            if problem:
                ok = False
                logger.warning(
                    "Refused a sign-in to %r with the default password %s (from %s). It works only straight from this "
                    "machine or the local network, by an IP address or a local name, within %d hours of the first "
                    "start. Set a password with: %s", user["username"], problem,
                    printable(request.client.host) if request.client else "an unknown address",
                    accounts.DEFAULT_PASSWORD_HOURS, accounts.RESET_COMMAND,
                )
        if not ok:
            count_failure(request, name)
            record("login_failed", request, user_id=user["id"] if user else None, username=name)
            return _fail(401, WRONG_LOGIN, "invalid_credentials")
        count_success(request, name)
        if rehash:
            try:
                new_hash = await hashed(passwords.hash_password, body.password)
                auth_store.update_user(user["id"], password_hash=new_hash)
            except HashBusy:
                pass  # the next sign-in re-hashes it
        if await run_in_threadpool(auth_store.has_two_step, user["id"]):
            return second.begin(request, user, known=known)
        return start_session(request, user)

    def start_session(request: Request, user: dict[str, Any], extra: dict[str, Any] | None = None) -> JSONResponse:
        """Sign ``user`` in: a new session in place of the one this browser had, the browser marked as a known device
        of the account, and the account's notices (shown once)."""
        settings = get_settings()
        auth_store = store()
        previous = accounts.session_token(request)
        if previous:
            auth_store.delete_session(accounts.token_hash(previous))
        user_agent = request.headers.get("user-agent", "")
        token = accounts.new_session(auth_store, settings, user["id"], user_agent=user_agent, ip=client_ip(request))
        record("login", request, user_id=user["id"], username=user["username"])
        identity = accounts.resolve_session(auth_store, settings, token)
        notices = [NOTICES[kind] for kind in auth_store.take_notices(user["id"]) if kind in NOTICES]
        response = JSONResponse({**me_view(identity), **(extra or {}), **({"notices": notices} if notices else {})})
        response.headers.append("Set-Cookie", accounts.session_cookie(token, settings.os_session_max_days * 86400))
        response.headers.append("Set-Cookie", accounts.remember_device(auth_store, request, user["id"],
                                                                       user_agent=user_agent))
        response.headers["Cache-Control"] = "no-store"
        return response

    @router.post("/api/auth/logout", status_code=204)
    def logout(request: Request):
        """Ends this browser's session; answers 204 whether or not there was one."""
        settings = get_settings()
        token = accounts.session_token(request)
        if token:
            auth_store = accounts.store_for(settings)
            row = auth_store.get_session(accounts.token_hash(token))
            if row is not None:
                auth_store.delete_session(row["id_hash"])
                record("logout", request, user_id=row["user_id"])
        response = Response(status_code=204)
        response.headers.append("Set-Cookie", accounts.cleared_cookie())
        return response

    @router.get("/api/auth/me")
    def me(request: Request):
        """The signed-in account ({user, via, must_change_password, reauth_required}), or {user: null}."""
        return me_view(request_identity(request))

    # ── The password ─────────────────────────────────────────────────────────

    async def check_password(request: Request, identity: accounts.Identity, password: str
                             ) -> tuple[dict[str, Any] | None, JSONResponse | None]:
        auth_store = store()
        user = auth_store.get_user(identity.user_id)
        if user is None:
            raise _http_error(401, "Sign in to continue.", "login_required")
        known = accounts.known_device(auth_store, request, user["id"])
        result = await checked(request, user["username"], user["password_hash"], password, known=known)
        if isinstance(result, JSONResponse):
            return None, result
        if not result[0]:
            count_failure(request, user["username"])
            record("password_check_failed", request, user_id=user["id"], username=user["username"])
            return None, _fail(403, "That isn't your current password.", "wrong_password", param="current")
        count_success(request, user["username"])
        return user, None

    @router.post("/api/auth/password")
    async def change_password(body: PasswordBody, request: Request):
        """Change your own password. Your other sessions end and your other known devices are forgotten; this one
        stays signed in."""
        identity = session_identity(request)
        user, refused = await check_password(request, identity, body.current)
        if refused is not None:
            return refused
        problem = passwords.check_new_password(body.new, user["username"])
        if problem is None and body.new == body.current:
            problem = "The new password must differ from the current one."
        if problem:
            return _fail(422, problem, "weak_password", param="new")
        try:
            new_hash = await hashed(passwords.hash_password, body.new)
        except HashBusy:
            return busy()
        now = time.time()
        auth_store = store()
        auth_store.update_user(user["id"], password_hash=new_hash, must_change_password=0, default_password=0,
                               password_changed_at=now)
        auth_store.delete_sessions_for(user["id"], keep=identity.session_hash)
        auth_store.delete_devices_for(user["id"], keep=accounts.device_hash(request, user["id"]))
        twostep.pending.end_for(user["id"])
        # The password alone is a recent sign-in only for an account without two-step sign-in.
        authenticated_at = identity.authenticated_at
        if not auth_store.has_two_step(user["id"]):
            auth_store.set_authenticated(identity.session_hash, now)
            authenticated_at = now
        record("password_changed", request, user_id=user["id"], username=user["username"])
        return me_view(accounts.Identity(
            user_id=user["id"], username=user["username"], role=user["role"], via="session",
            session_hash=identity.session_hash, authenticated_at=authenticated_at))

    @router.post("/api/auth/reauth")
    async def reauth(body: ProofBody, request: Request):
        """Enter the password again, for the sensitive actions that ask for it (reauth_required); with two-step
        sign-in, also a second step (403 second_step_required lists them)."""
        _, refused = await second.check_proof(request, body)
        if refused is not None:
            return refused
        return {"ok": True}

    # ── Your sessions ────────────────────────────────────────────────────────

    @router.get("/api/auth/sessions")
    def list_sessions(request: Request):
        """Your signed-in browsers and apps, the most recently used first; ``current`` marks this one. ``devices``:
        the browsers that signed in to your account before, whose sign-ins skip the wait that guesses from many
        addresses cause."""
        identity = identity_of(request)
        if identity.user_id is None:
            return {"sessions": [], "devices": []}
        auth_store = store()
        rows = auth_store.list_sessions(identity.user_id)
        here = accounts.device_hash(request, identity.user_id)
        devices = [accounts.device_view(row, here) for row in auth_store.list_devices(identity.user_id)]
        return {"devices": devices, "sessions": [{
            "id": row["public_id"],
            "created_at": accounts.iso(row["created_at"]),
            "last_seen_at": accounts.iso(row["last_seen_at"]),
            "expires_at": accounts.iso(row["expires_at"]),
            "user_agent": row["user_agent"],
            "ip": row["ip"],
            "current": row["id_hash"] == identity.session_hash,
        } for row in rows]}

    @router.delete("/api/auth/sessions")
    def end_other_sessions(request: Request):
        """Sign out everywhere else: every session of yours but this one, and every known device but this one."""
        identity = identity_of(request)
        if identity.user_id is None:
            return {"ended": 0}
        auth_store = store()
        ended = auth_store.delete_sessions_for(identity.user_id, keep=identity.session_hash)
        auth_store.delete_devices_for(identity.user_id, keep=accounts.device_hash(request, identity.user_id))
        record("sessions_ended", request, user_id=identity.user_id, username=identity.username)
        return {"ended": ended}

    @router.delete("/api/auth/sessions/{session_id}", status_code=204)
    def end_session(session_id: str, request: Request):
        identity = identity_of(request)
        auth_store = store()
        current = auth_store.get_session(identity.session_hash) if identity.session_hash else None
        if identity.user_id is None or not auth_store.delete_user_session(identity.user_id, session_id):
            raise _http_error(404, "No such session.", "session_not_found")
        response = Response(status_code=204)
        if current is not None and current["public_id"] == session_id:
            response.headers.append("Set-Cookie", accounts.cleared_cookie())
        return response

    @router.delete("/api/auth/devices/{device_id}", status_code=204)
    def forget_device(device_id: int, request: Request):
        """Forget one of your known devices: its sign-ins wait like any other browser's until one succeeds."""
        identity = identity_of(request)
        if identity.user_id is None or not store().delete_device(identity.user_id, device_id):
            raise _http_error(404, "No such device.", "device_not_found")
        return Response(status_code=204)

    # ── API tokens ───────────────────────────────────────────────────────────

    def find_token(token_id: int, identity: accounts.Identity) -> dict[str, Any]:
        """A token of yours, or anyone's for an admin; 404 otherwise."""
        row = store().get_token(token_id)
        if row is None or (row["user_id"] != identity.user_id and not identity.is_admin):
            raise _http_error(404, "No such token.", "token_not_found")
        return row

    @router.get("/api/auth/tokens")
    def list_tokens(request: Request):
        """Your API tokens, newest first: never the token itself, only its first characters (``prefix``)."""
        identity = identity_of(request)
        return {"tokens": [accounts.token_view(row) for row in store().list_tokens(identity.user_id)]}

    @router.post("/api/auth/tokens", status_code=201)
    def create_token(body: NewTokenBody, request: Request):
        """A new API token for scripts and integrations, with your role. Needs a sign-in in this browser within the last
        15 minutes. The answer holds the token once; only its SHA-256 is kept."""
        identity = session_identity(request)
        require_recent_sign_in(identity)
        name = body.name.strip()
        if not 1 <= len(name) <= TOKEN_NAME_MAX or not name.isprintable():
            return _fail(422, f"The name needs 1 to {TOKEN_NAME_MAX} characters.", "validation_error", param="name")
        token = accounts.new_token()
        now = time.time()
        expires_at = now + body.expires_days * 86400 if body.expires_days else None
        row = store().create_token(user_id=identity.user_id, name=name, token_hash=accounts.token_hash(token),
                                   prefix=token[:accounts.TOKEN_SHOWN_CHARS], now=now, expires_at=expires_at,
                                   cap=TOKENS_PER_USER)
        if row is None:
            return _fail(409, f"You have {TOKENS_PER_USER} tokens: revoke one first.", "too_many_tokens")
        record("token_created", request, user_id=identity.user_id, username=identity.username)
        return {**accounts.token_view(row), "token": token}

    @router.delete("/api/auth/tokens/{token_id}", status_code=204)
    def revoke_token(token_id: int, request: Request):
        """Revoke one of your tokens; an admin may revoke anyone's, from a signed-in browser."""
        identity = identity_of(request)
        row = find_token(token_id, identity)
        if row["user_id"] != identity.user_id:
            require_browser_sign_in(identity)
        store().delete_token(row["id"])
        record("token_revoked", request, user_id=row["user_id"], username=row.get("username") or "")
        return Response(status_code=204)

    @router.get("/api/auth/users/{user_id}/tokens")
    def list_user_tokens(user_id: int):
        """Admin: a user's API tokens."""
        find_user(user_id)
        return {"tokens": [accounts.token_view(row) for row in store().list_tokens(user_id)]}

    # ── Users (admin) ────────────────────────────────────────────────────────

    def find_user(user_id: int) -> dict[str, Any]:
        user = store().get_user(user_id)
        if user is None:
            raise _http_error(404, "No such user.", "user_not_found")
        return user

    def last_admin() -> HTTPException:
        return _http_error(409, "This is the only admin left: make another admin first.", "last_admin")

    @router.get("/api/auth/users")
    def list_users():
        auth_store = store()
        two_step = auth_store.two_step_users()
        return {"users": [accounts.user_view(row, row["id"] in two_step) for row in auth_store.list_users()]}

    @router.post("/api/auth/users", status_code=201)
    async def create_user(body: NewUserBody, request: Request):
        """A new account. With ``must_change_password`` (the default) its first sign-in must choose a new one."""
        require_browser_sign_in(identity_of(request))
        name = body.username.strip()
        problem = accounts.check_username(name)
        if problem:
            return _fail(422, problem, "validation_error", param="username")
        problem = passwords.check_new_password(body.password, name)
        if problem:
            return _fail(422, problem, "weak_password", param="password")
        auth_store = store()
        taken = _fail(409, f"There is already a user named {name}.", "username_taken", param="username")
        if auth_store.find_user(name) is not None:
            return taken
        try:
            password_hash = await hashed(passwords.hash_password, body.password)
        except HashBusy:
            return busy()
        try:
            user = auth_store.create_user(name, password_hash, body.role, now=time.time(),
                                          must_change_password=body.must_change_password)
        except sqlite3.IntegrityError:  # another request took the name while this one hashed
            return taken
        record("user_created", request, user_id=user["id"], username=name)
        return accounts.user_view(user)

    @router.patch("/api/auth/users/{user_id}")
    async def change_user(user_id: int, body: UserChangeBody, request: Request):
        """Change a user's role, disable or enable it, or set a new password, which it must change at its next
        sign-in. Disabling it ends its sessions and forgets its known devices; setting a password does too and
        revokes its API tokens."""
        require_browser_sign_in(identity_of(request))
        user = find_user(user_id)
        role = body.role or user["role"]
        disabled = user["disabled"] if body.disabled is None else int(body.disabled)
        changes: dict[str, Any] = {"role": role, "disabled": int(disabled)}
        if body.password is not None:
            problem = passwords.check_new_password(body.password, user["username"])
            if problem:
                return _fail(422, problem, "weak_password", param="password")
            try:
                new_hash = await hashed(passwords.hash_password, body.password)
            except HashBusy:
                return busy()
            changes.update(password_hash=new_hash, must_change_password=1, default_password=0,
                           password_changed_at=time.time())
        auth_store = store()
        if not auth_store.change_keeping_an_admin(user_id, changes):
            raise last_admin()
        if disabled or body.password is not None:
            auth_store.delete_sessions_for(user_id)
            auth_store.delete_devices_for(user_id)
            twostep.pending.end_for(user_id)
        if body.password is not None:
            auth_store.delete_tokens_for(user_id)
        record("user_changed", request, user_id=user_id, username=user["username"])
        return accounts.user_view(find_user(user_id), auth_store.has_two_step(user_id))

    @router.delete("/api/auth/users/{user_id}", status_code=204)
    def delete_user(user_id: int, request: Request):
        identity = identity_of(request)
        require_browser_sign_in(identity)
        user = find_user(user_id)
        if user_id == identity.user_id:
            raise _http_error(409, "You can't delete your own account.", "own_account")
        auth_store = store()
        if not auth_store.change_keeping_an_admin(user_id, None):
            raise last_admin()
        # Everything it saved goes with it (Disable keeps both).
        ownership.remove_account_data(user_id)
        record("user_deleted", request, user_id=user_id, username=user["username"])
        return Response(status_code=204)

    second = TwoStep(SimpleNamespace(
        get_settings=get_settings, store=store, identity_of=identity_of, session_identity=session_identity,
        require_recent_sign_in=require_recent_sign_in, require_browser_sign_in=require_browser_sign_in,
        record=record, check_password=check_password, start_session=start_session, find_user=find_user, fail=_fail,
        http_error=_http_error, client_ip=client_ip, from_own_page=_from_own_page,
        is_secure_transport=lambda request: accounts.is_secure_transport(request, get_settings()),
    ))
    second.add_routes(router)
    return router
