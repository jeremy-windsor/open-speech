"""The two-step sign-in API under /api/auth: the second step of a sign-in, and setting it up in Settings › Account
(the authenticator app, recovery codes, passkeys), turning it off, and an admin's reset. src/auth/twostep.py has the
rules; src/auth/routes.py the helpers these share with signing in."""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src.auth import core as accounts
from src.auth import twostep
from src.auth.store import printable

logger = logging.getLogger(__name__)

WRONG_CODE = "That code isn't right."
WRONG_RECOVERY = "That recovery code isn't right, or was used already."
WRONG_PASSKEY = "That passkey isn't one of this account's, or didn't answer."
SIGN_IN_AGAIN = "Your sign-in timed out. Enter your password again."
KEY_UNAVAILABLE = ("Two-step codes are unavailable right now; use a recovery code or a passkey. An admin sees why in "
                   "the server log.")
KEY_SETUP_UNAVAILABLE = "The server can't use its two-step sign-in key right now. An admin sees why in the server log."
TOTP_LOCKED = ("Too many wrong codes for this account: authenticator codes are refused for an hour. Use a recovery "
               "code or a passkey.")


class PasskeyResponse(BaseModel):
    clientDataJSON: str = Field(max_length=8192)
    attestationObject: str | None = Field(None, max_length=65536)
    authenticatorData: str | None = Field(None, max_length=8192)
    signature: str | None = Field(None, max_length=2048)
    userHandle: str | None = Field(None, max_length=512)
    transports: list[str] | None = Field(None, max_length=10)


class PasskeyCredential(BaseModel):
    """A browser's PublicKeyCredential as JSON (base64url without padding)."""

    id: str = Field(max_length=1400)
    rawId: str = Field(max_length=1400)
    type: str = Field(max_length=32)
    response: PasskeyResponse
    authenticatorAttachment: str | None = Field(None, max_length=32)

    def as_json(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


class SecondStepBody(BaseModel):
    code: str | None = Field(None, max_length=64)
    recovery_code: str | None = Field(None, max_length=64)
    passkey: PasskeyCredential | None = None


class ProofBody(SecondStepBody):
    """The password and, when the account has two-step sign-in, a second step."""

    password: str = Field(max_length=1024)


class CodeBody(BaseModel):
    code: str = Field(max_length=64)


class NewPasskeyBody(BaseModel):
    name: str = Field(max_length=200)
    passkey: PasskeyCredential


class PasskeyNameBody(BaseModel):
    name: str = Field(max_length=200)


class TwoStep:
    """The second step, for signing in and for the actions that ask for the password again. ``h`` holds the helpers
    of src/auth/routes.py."""

    def __init__(self, h) -> None:
        self.h = h

    def settings(self):
        return self.h.get_settings()

    def store(self):
        return self.h.store()

    def has_two_step(self, user_id: int) -> bool:
        return self.store().has_two_step(user_id)

    def methods(self, request: Request, user_id: int) -> dict[str, Any]:
        return twostep.methods_for(self.store(), user_id, twostep.relying_party(request, self.settings()))

    # ── Signing in: the pending sign-in ──────────────────────────────────────

    def begin(self, request: Request, user: dict[str, Any], *, known: bool = False) -> JSONResponse:
        """The answer to a right password when the account has two-step sign-in: no session yet, a pending sign-in
        behind its own cookie, and the second steps it can use here. ``known``: the browser is a known device of
        the account."""
        token = twostep.pending.create(user["id"], user["username"], known=known)
        self.h.record("login_password_ok", request, user_id=user["id"], username=user["username"])
        response = JSONResponse({"user": None, "second_step_required": True, **self.methods(request, user["id"])})
        response.headers.append("Set-Cookie", twostep.pending_cookie(token))
        response.headers["Cache-Control"] = "no-store"
        return response

    def expired(self, message: str = SIGN_IN_AGAIN) -> JSONResponse:
        response = self.h.fail(401, message, "second_step_expired")
        response.headers.append("Set-Cookie", twostep.cleared_pending_cookie())
        return response

    def required(self, request: Request, user_id: int) -> JSONResponse:
        return JSONResponse(status_code=403, content={"error": {
            "message": "Enter a code from your authenticator app, a recovery code, or use a passkey.",
            "code": "second_step_required", **self.methods(request, user_id)}})

    def _pending_request_problem(self, request: Request) -> JSONResponse | None:
        if not self.h.is_secure_transport(request):
            return self.h.fail(403, "Signing in needs HTTPS (or this machine's own localhost address).",
                               "https_required")
        if not self.h.from_own_page(request):
            return self.h.fail(403, "Cross-site request refused: signing in must come from this server's own page.",
                               "cross_site")
        return None

    # ── Wrong codes ──────────────────────────────────────────────────────────

    def code_wait(self, request: Request, username: str) -> JSONResponse | None:
        """The 429 while this address may not try a code for this account: counted apart from passwords."""
        ip = self.h.client_ip(request)
        locked = twostep.code_limits.retry_after(ip, username, self.settings().os_auth_failure_limit)
        if locked is not None:
            return self.h.fail(429, "Too many wrong codes from this address. Try again later.", "auth_locked",
                               headers={"Retry-After": str(locked)})
        wait = twostep.code_delay.retry_after(accounts.throttle_key(ip, username))
        if wait is None:
            return None
        return self.h.fail(429, f"Too many wrong codes for this account. Try again in {wait} s.", "login_delayed",
                           headers={"Retry-After": str(wait)})

    def code_failed(self, request: Request, username: str) -> None:
        ip = self.h.client_ip(request)
        twostep.code_delay.record_failure(accounts.throttle_key(ip, username))
        if twostep.code_limits.record_failure(ip, username, self.settings().os_auth_failure_limit):
            logger.warning("Too many wrong codes from %s (last for %s); refusing them for a while.", printable(ip),
                           printable(repr(username[:64])))

    def code_right(self, request: Request, username: str) -> None:
        ip = self.h.client_ip(request)
        twostep.code_delay.reset(accounts.throttle_key(ip, username))
        twostep.code_limits.record_success(ip, username, self.settings().os_auth_failure_limit)

    def _totp_wrong(self, request: Request, user: dict[str, Any]) -> None:
        """Count a wrong authenticator code toward the account's hourly ceiling, from any address."""
        if twostep.totp_ceiling.record(str(user["id"])):
            logger.warning("%d wrong authenticator codes for %s within an hour, from any address: its codes are "
                           "refused for an hour; recovery codes and passkeys still work.", twostep.TOTP_CEILING,
                           user["username"])
            self.store().record_event("totp_locked", now=time.time(), user_id=user["id"],
                                      username_tried=user["username"], ip=self.h.client_ip(request))
            self.store().add_notice(user["id"], "totp_locked", time.time())

    # ── Checking a second step ───────────────────────────────────────────────

    def _check(self, request: Request, user: dict[str, Any], body: SecondStepBody, bind: str
               ) -> tuple[str | None, tuple]:
        """(the method, ()) for a right second step, or (None, (message, code[, status])). Each code, recovery code
        and challenge is taken as it is checked, so it works once also when two requests race for it."""
        store = self.store()
        user_id = user["id"]
        if body.passkey is not None:
            challenge = twostep.challenges.take("assert", bind)
            if challenge is None:
                return None, ("The passkey request timed out. Try again.", "passkey_expired")
            credential = body.passkey.as_json()
            row = store.find_passkey(str(credential.get("rawId", "")).rstrip("="))
            if row is None or row["user_id"] != user_id:
                return None, (WRONG_PASSKEY, "wrong_passkey")
            count = twostep.verify_assertion(credential, challenge, row)
            if count is None:
                return None, (WRONG_PASSKEY, "wrong_passkey")
            store.use_passkey(row["id"], count, time.time())
            return "passkey", ()
        if body.recovery_code:
            code_hash = twostep.recovery_hash(body.recovery_code)
            if code_hash and store.use_recovery_code(user_id, code_hash):
                return "recovery", ()
            return None, (WRONG_RECOVERY, "wrong_code")
        if twostep.totp_ceiling.retry_after(str(user_id)) is not None:
            return None, (TOTP_LOCKED, "totp_locked", 429)
        row = store.get_totp(user_id)
        confirmed = row is not None and row["confirmed"]
        secret = twostep.totp_secret(self.settings(), row) if confirmed else None
        if confirmed and secret is None:  # the key is refused or missing: no code can be checked, none is wrong
            return None, (KEY_UNAVAILABLE, "key_unavailable", 503)
        step = twostep.matching_step(secret, body.code, time.time()) if secret else None
        if step is None:
            self._totp_wrong(request, user)
            return None, (WRONG_CODE, "wrong_code")
        if not store.accept_totp_step(user_id, step):
            return None, ("That code was used already. Wait for the next one.", "code_used")
        return "totp", ()

    async def prove(self, request: Request, user: dict[str, Any], body: SecondStepBody, *, bind: str, status: int
                    ) -> tuple[str | None, JSONResponse | None]:
        """(the method, None) for a right second step in ``body``; (None, the refusal) for a wrong one or while
        wrong ones wait; (None, None) when it carries none. Wrong codes count per address and account like wrong
        passwords, in counters of their own, and only one is checked at a time per account."""
        if not (body.code or body.recovery_code or body.passkey is not None):
            return None, None
        username = user["username"]
        waiting = self.code_wait(request, username)
        if waiting is not None:
            return None, waiting
        ip = self.h.client_ip(request)
        if not twostep.code_limits.enter(ip, username):
            return None, self.h.fail(429, "Another code is being checked. Try again in a moment.", "auth_busy",
                                     headers={"Retry-After": "1"})
        try:
            method, refusal = await run_in_threadpool(self._check, request, user, body, bind)
        finally:
            twostep.code_limits.leave(ip, username)
        if method is not None:
            self.code_right(request, username)
            return method, None
        message, code, *rest = refusal
        if code == "key_unavailable":  # not a wrong code: nothing is counted
            return None, self.h.fail(503, message, code, headers={"Retry-After": "60"})
        if rest:  # the account's ceiling: no new count, a wait
            wait = twostep.totp_ceiling.retry_after(str(user["id"])) or twostep.TOTP_LOCK_S
            return None, self.h.fail(rest[0], message, code, headers={"Retry-After": str(wait)})
        self.code_failed(request, username)
        self.h.record("second_step_failed", request, user_id=user["id"], username=username)
        return None, self.h.fail(status, message, code)

    async def check_proof(self, request: Request, body: ProofBody):
        """(the account, None) when ``body`` has the session's password and, with two-step sign-in on, a second
        step; (None, the refusal) otherwise. A right proof is a fresh sign-in for the session."""
        identity = self.h.session_identity(request)
        user, refused = await self.h.check_password(request, identity, body.password)
        if refused is not None:
            return None, refused
        store = self.store()
        if store.has_two_step(user["id"]):
            method, refused = await self.prove(
                request, user, body, bind=twostep.session_bind(identity.session_hash), status=403)
            if refused is not None:
                return None, refused
            if method is None:
                return None, self.required(request, user["id"])
        store.set_authenticated(identity.session_hash, time.time())
        return user, None

    def turned_on(self, request: Request, identity, was_on: bool) -> dict[str, Any]:
        """What enrolling a first second step adds: recovery codes, shown once, and the other sessions end (they
        signed in with the password alone)."""
        store = self.store()
        if was_on:
            return {"recovery_codes": None}
        codes = twostep.new_recovery_codes()
        store.replace_recovery_codes(identity.user_id, [twostep.recovery_hash(code) for code in codes])
        store.delete_sessions_for(identity.user_id, keep=identity.session_hash)
        twostep.pending.end_for(identity.user_id)
        self.h.record("two_step_on", request, user_id=identity.user_id, username=identity.username)
        return {"recovery_codes": codes}

    def status(self, request: Request, user_id: int) -> dict[str, Any]:
        return twostep.status_view(self.store(), user_id, twostep.relying_party(request, self.settings()))

    # ── The routes ───────────────────────────────────────────────────────────

    def add_routes(self, router: APIRouter) -> None:
        h = self.h

        @router.post("/api/auth/second-step")
        async def second_step(body: SecondStepBody, request: Request):
            """The second step of a sign-in: a code from the authenticator app, a recovery code or a passkey. Needs
            the pending sign-in the password started (its cookie); issues the session."""
            problem = self._pending_request_problem(request)
            if problem is not None:
                return problem
            token = twostep.pending_token(request)
            entry = twostep.pending.take(token)
            if entry is None:
                return self.expired()
            store = self.store()
            user = await run_in_threadpool(store.get_user, entry.user_id)
            if user is None or user["disabled"] or not store.has_two_step(user["id"]):
                return self.expired()
            method, refused = await self.prove(request, user, body, bind=twostep.pending_bind(token), status=401)
            if method is None:
                if refused is None or refused.status_code in (429, 503):
                    twostep.pending.put_back(token, entry)
                    return refused or h.fail(422, "Enter a code, a recovery code, or use a passkey.",
                                             "validation_error", param="code")
                if not twostep.pending.failed(token, entry):
                    return self.expired("Too many wrong codes. Enter your password again.")
                return refused
            extra = {}
            if method == "recovery":
                extra["recovery_codes_left"] = store.count_recovery_codes(user["id"])
            h.record(f"second_step_{method}", request, user_id=user["id"], username=user["username"])
            response = h.start_session(request, user, extra)
            response.headers.append("Set-Cookie", twostep.cleared_pending_cookie())
            return response

        @router.post("/api/auth/second-step/passkey-options")
        def second_step_passkey_options(request: Request):
            """The challenge for signing in with a passkey (navigator.credentials.get), for the pending sign-in."""
            problem = self._pending_request_problem(request)
            if problem is not None:
                return problem
            token = twostep.pending_token(request)
            entry = twostep.pending.peek(token)
            if entry is None:
                return self.expired()
            return self._assertion_options(request, entry.user_id, twostep.pending_bind(token))

        @router.post("/api/auth/passkeys/assert-options")
        def session_passkey_options(request: Request):
            """The challenge for proving it is you with a passkey, when the password is asked again or two-step
            sign-in is turned off."""
            identity = h.session_identity(request)
            return self._assertion_options(request, identity.user_id, twostep.session_bind(identity.session_hash))

        @router.get("/api/auth/two-step")
        def two_step_status(request: Request):
            """Your two-step sign-in: on or off, the authenticator app, recovery codes left, passkeys, and whether
            this page can add or use passkeys."""
            identity = h.identity_of(request)
            return self.status(request, identity.user_id)

        @router.post("/api/auth/two-step/totp")
        async def start_totp(body: ProofBody, request: Request):
            """Start setting up an authenticator app: a new secret, as text, an otpauth:// link and a QR code of it
            (SVG). It is on only once a code from it is confirmed. Needs the password, and a second step when
            two-step sign-in is on."""
            identity = h.session_identity(request)
            _, refused = await self.check_proof(request, body)
            if refused is not None:
                return refused
            secret = twostep.new_secret()
            try:
                sealed = twostep.box_for(self.settings()).seal(secret, twostep.totp_context(identity.user_id))
            except twostep.KeyUnavailable as exc:
                logger.error("Can't set up an authenticator app: the two-step sign-in key: %s", exc)
                return h.fail(503, KEY_SETUP_UNAVAILABLE, "key_unavailable")
            if not self.store().start_totp(identity.user_id, sealed, time.time()):
                return h.fail(409, "The authenticator app is set up already.", "already_on")
            uri = twostep.otpauth_uri(secret, identity.username)
            text = twostep.secret_text(secret)
            response = JSONResponse({"secret": " ".join(text[i:i + 4] for i in range(0, len(text), 4)),
                                     "uri": uri, "qr_svg": twostep.qr_svg(uri)})
            response.headers["Cache-Control"] = "no-store"
            return response

        @router.post("/api/auth/two-step/totp/confirm")
        async def confirm_totp(body: CodeBody, request: Request):
            """Turn the authenticator app on with a code from it. When it is the first second step, the answer holds
            the recovery codes (shown once) and your other devices are signed out."""
            identity = h.session_identity(request)
            h.require_recent_sign_in(identity)
            store = self.store()
            waiting = self.code_wait(request, identity.username)
            if waiting is not None:
                return waiting
            row = store.get_totp(identity.user_id)
            if row is None or row["confirmed"]:
                return h.fail(409, "Start setting up the authenticator app again.", "not_started")
            secret = twostep.totp_secret(self.settings(), row)
            if secret is None:
                return h.fail(503, KEY_SETUP_UNAVAILABLE, "key_unavailable")
            step = twostep.matching_step(secret, body.code, time.time())
            if step is None or not store.accept_totp_step(identity.user_id, step):
                self.code_failed(request, identity.username)
                return h.fail(422, "That code isn't right. Check that the device's clock is right and enter the "
                                   "newest code.", "wrong_code", param="code")
            self.code_right(request, identity.username)
            was_on = store.has_two_step(identity.user_id)
            store.confirm_totp(identity.user_id)
            h.record("totp_added", request, user_id=identity.user_id, username=identity.username)
            codes = self.turned_on(request, identity, was_on)
            return {**self.status(request, identity.user_id), **codes}

        @router.post("/api/auth/two-step/recovery-codes")
        async def new_recovery_codes(body: ProofBody, request: Request):
            """New recovery codes in place of the old ones: needs the password and a second step. Shown once."""
            user, refused = await self.check_proof(request, body)
            if refused is not None:
                return refused
            store = self.store()
            if not store.has_two_step(user["id"]):
                return h.fail(409, "Turn on two-step sign-in first.", "two_step_off")
            codes = twostep.new_recovery_codes()
            store.replace_recovery_codes(user["id"], [twostep.recovery_hash(code) for code in codes])
            h.record("recovery_codes_new", request, user_id=user["id"], username=user["username"])
            response = JSONResponse({**self.status(request, user["id"]), "recovery_codes": codes})
            response.headers["Cache-Control"] = "no-store"
            return response

        @router.post("/api/auth/two-step/off")
        async def turn_off(body: ProofBody, request: Request):
            """Turn two-step sign-in off: the authenticator app, passkeys and recovery codes go. Needs the password
            and a second step."""
            user, refused = await self.check_proof(request, body)
            if refused is not None:
                return refused
            store = self.store()
            store.clear_two_step(user["id"])
            h.record("two_step_off", request, user_id=user["id"], username=user["username"])
            return self.status(request, user["id"])

        @router.post("/api/auth/passkeys/register-options")
        async def passkey_register_options(body: ProofBody, request: Request):
            """The challenge for adding a passkey (navigator.credentials.create). Needs HTTPS, this server's host
            name and the password, and a second step when two-step sign-in is on."""
            identity = h.session_identity(request)
            rp = twostep.relying_party(request, self.settings())
            if not rp.available:
                return h.fail(409, rp.problem, "passkey_unavailable")
            _, refused = await self.check_proof(request, body)
            if refused is not None:
                return refused
            existing = [row["credential_id"] for row in self.store().list_passkeys(identity.user_id)]
            challenge = twostep.challenges.issue("register", twostep.session_bind(identity.session_hash), rp)
            return twostep.registration_options(rp, identity.user_id, identity.username, existing, challenge)

        @router.post("/api/auth/passkeys", status_code=201)
        def add_passkey(body: NewPasskeyBody, request: Request):
            """Add the passkey the browser made for the last register-options. When it is the first second step, the
            answer holds the recovery codes (shown once) and your other devices are signed out."""
            identity = h.session_identity(request)
            h.require_recent_sign_in(identity)
            name = body.name.strip()
            if not 1 <= len(name) <= twostep.PASSKEY_NAME_MAX or not name.isprintable():
                return h.fail(422, f"The name needs 1 to {twostep.PASSKEY_NAME_MAX} characters.", "validation_error",
                              param="name")
            challenge = twostep.challenges.take("register", twostep.session_bind(identity.session_hash))
            rp = twostep.relying_party(request, self.settings())
            if challenge is None or (challenge.rp_id, challenge.origin) != (rp.rp_id, rp.origin):
                return h.fail(409, "The passkey request timed out. Try again.", "passkey_expired")
            made = twostep.verify_registration(body.passkey.as_json(), challenge)
            if made is None:
                return h.fail(422, "The passkey couldn't be checked. Try again.", "passkey_refused")
            store = self.store()
            was_on = store.has_two_step(identity.user_id)
            row = store.add_passkey(user_id=identity.user_id, credential_id=made.credential_id,
                                    public_key=made.public_key, sign_count=made.sign_count, rp_id=challenge.rp_id,
                                    name=name, transports=made.transports, now=time.time(),
                                    cap=twostep.PASSKEYS_PER_USER)
            if row is None:
                return h.fail(409, f"That passkey is added already, or you have {twostep.PASSKEYS_PER_USER}.",
                              "passkey_not_added")
            h.record("passkey_added", request, user_id=identity.user_id, username=identity.username)
            codes = self.turned_on(request, identity, was_on)
            return {**self.status(request, identity.user_id), **codes, "passkey": twostep.passkey_view(row, rp)}

        def own_passkey(request: Request, passkey_id: int):
            identity = h.identity_of(request)
            if self.store().get_passkey(identity.user_id, passkey_id) is None:
                raise h.http_error(404, "No such passkey.", "passkey_not_found")
            return h.session_identity(request)

        @router.patch("/api/auth/passkeys/{passkey_id}")
        def rename_passkey(passkey_id: int, body: PasskeyNameBody, request: Request):
            identity = own_passkey(request, passkey_id)
            name = body.name.strip()
            if not 1 <= len(name) <= twostep.PASSKEY_NAME_MAX or not name.isprintable():
                return h.fail(422, f"The name needs 1 to {twostep.PASSKEY_NAME_MAX} characters.", "validation_error",
                              param="name")
            store = self.store()
            store.rename_passkey(identity.user_id, passkey_id, name)
            return twostep.passkey_view(store.get_passkey(identity.user_id, passkey_id),
                                        twostep.relying_party(request, self.settings()))

        @router.delete("/api/auth/passkeys/{passkey_id}", status_code=204)
        def delete_passkey(passkey_id: int, request: Request):
            """Delete a passkey; not the only second step (turning two-step sign-in off removes that)."""
            identity = own_passkey(request, passkey_id)
            h.require_recent_sign_in(identity)
            deleted = self.store().delete_passkey_keeping_a_method(identity.user_id, passkey_id)
            if deleted is False:
                return h.fail(409, "This passkey is your only second step. Turn two-step sign-in off instead.",
                              "last_method")
            h.record("passkey_deleted", request, user_id=identity.user_id, username=identity.username)
            return Response(status_code=204)

        @router.delete("/api/auth/users/{user_id}/two-step", status_code=204)
        def reset_two_step(user_id: int, request: Request):
            """Admin: turn off another account's two-step sign-in (a lost phone or key). It is signed out
            everywhere and its known devices are forgotten; its API tokens keep working."""
            identity = h.identity_of(request)
            h.require_browser_sign_in(identity)
            user = h.find_user(user_id)
            if user_id == identity.user_id:
                return h.fail(409, "Turn your own two-step sign-in off in Settings › Account.", "own_account")
            store = self.store()
            store.clear_two_step(user_id)
            store.delete_sessions_for(user_id)
            store.delete_devices_for(user_id)
            twostep.pending.end_for(user_id)
            h.record("two_step_reset", request, user_id=user_id, username=user["username"])
            logger.warning("%s reset the two-step sign-in of %s and signed it out everywhere.", identity.username,
                           user["username"])
            return Response(status_code=204)

    def _assertion_options(self, request: Request, user_id: int, bind: str):
        rp = twostep.relying_party(request, self.settings())
        if not rp.available:
            return self.h.fail(409, rp.problem, "passkey_unavailable")
        keys = [row["credential_id"] for row in self.store().list_passkeys(user_id) if row["rp_id"] == rp.rp_id]
        if not keys:
            return self.h.fail(409, "None of your passkeys works on this address.", "passkey_unavailable")
        challenge = twostep.challenges.issue("assert", bind, rp)
        return twostep.authentication_options(rp, keys, challenge)
