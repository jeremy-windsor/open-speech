"""Who may call each route. Default-deny: every route the app registers is listed here
(tests/test_auth.py walks them all), and a route missing from the list is admin-only.

- public: no sign-in (the web UI's files, /health, signed Reader audio links, signing in and out and the second
  step, who is signed in)
- self: any signed-in account, also one that must still change its password
- member: any signed-in account whose password is changed
- admin: admins only (signed in, or with an admin's API token)

Every account's data is its own, admins' too (src/auth/ownership.py): a route that takes an id answers 404 for
another account's (tests/test_ownership.py walks them all). The AI assistants are the server's: admins define them,
and every account picks the one it uses; no route a member may call takes an address for the server to contact
(tests/test_ownership.py walks them too).
"""

from __future__ import annotations

from starlette.routing import Match, Mount
from starlette.types import Scope

PUBLIC, SELF, MEMBER, ADMIN = "public", "self", "member", "admin"
POLICIES = (PUBLIC, SELF, MEMBER, ADMIN)

# policy  method  path (as the route declares it); WS is a WebSocket route.
_TABLE = """
public  GET     /health
public  GET     /web
public  GET     /static/v/{release}/{path:path}
public  HEAD    /static/v/{release}/{path:path}
public  GET     /favicon.ico
public  GET     /openapi.json
public  GET     /docs
public  GET     /docs/oauth2-redirect
public  GET     /redoc
public  GET     /v1/reader/media/{name}
public  POST    /api/auth/login
public  POST    /api/auth/logout
public  GET     /api/auth/me
public  POST    /api/auth/second-step
public  POST    /api/auth/second-step/passkey-options

self    POST    /api/auth/password
self    POST    /api/auth/reauth
self    POST    /api/auth/passkeys/assert-options

member  POST    /api/auth/ws-ticket
member  GET     /api/auth/sessions
member  DELETE  /api/auth/sessions
member  DELETE  /api/auth/sessions/{session_id}
member  DELETE  /api/auth/devices/{device_id}
member  GET     /api/auth/tokens
member  POST    /api/auth/tokens
member  DELETE  /api/auth/tokens/{token_id}
member  GET     /api/auth/two-step
member  POST    /api/auth/two-step/totp
member  POST    /api/auth/two-step/totp/confirm
member  POST    /api/auth/two-step/recovery-codes
member  POST    /api/auth/two-step/off
member  POST    /api/auth/passkeys/register-options
member  POST    /api/auth/passkeys
member  PATCH   /api/auth/passkeys/{passkey_id}
member  DELETE  /api/auth/passkeys/{passkey_id}
admin   DELETE  /api/auth/users/{user_id}/two-step
admin   GET     /api/auth/users/{user_id}/tokens
admin   GET     /api/auth/users
admin   POST    /api/auth/users
admin   PATCH   /api/auth/users/{user_id}
admin   DELETE  /api/auth/users/{user_id}

member  GET     /api/assistant
member  GET     /api/assistant/assistants
admin   POST    /api/assistant/assistants
admin   PUT     /api/assistant/assistants/{assistant_id}
admin   DELETE  /api/assistant/assistants/{assistant_id}
member  POST    /api/assistant/assistants/{assistant_id}/activate
admin   POST    /api/assistant/assistants/{assistant_id}/check
member  GET     /api/assistant/connection
admin   PUT     /api/assistant/connection
admin   DELETE  /api/assistant/connection
admin   POST    /api/assistant/connection/check
member  GET     /api/assistant/presets
admin   POST    /api/assistant/presets
member  GET     /api/assistant/presets/{preset_id}
admin   PUT     /api/assistant/presets/{preset_id}
admin   DELETE  /api/assistant/presets/{preset_id}
member  POST    /api/assistant/test
member  POST    /api/assistant/ask

member  POST    /v1/audio/transcriptions/batch
member  GET     /v1/audio/jobs
member  GET     /v1/audio/jobs/{job_id}
member  GET     /v1/audio/jobs/{job_id}/result
member  DELETE  /v1/audio/jobs/{job_id}

member  GET     /v1/models
member  GET     /v1/models/{model:path}
member  GET     /api/ps
admin   POST    /api/ps/{model:path}
admin   DELETE  /api/ps/{model:path}
member  GET     /api/models
member  GET     /api/models/{model_id:path}/status
member  GET     /api/models/{model_id:path}/progress
admin   POST    /api/models/{model_id:path}/load
admin   POST    /api/models/{model_id:path}/download
admin   POST    /api/models/{model_id:path}/prefetch
admin   DELETE  /api/models/{model_id:path}/artifacts
admin   DELETE  /api/models/{model_id:path}
admin   POST    /api/pull/{model:path}

member  POST    /v1/reader/documents
member  GET     /v1/reader/documents
member  GET     /v1/reader/documents/{document_id}
member  DELETE  /v1/reader/documents/{document_id}
member  PUT     /v1/reader/documents/{document_id}/progress
member  POST    /v1/reader/documents/{document_id}/render
member  POST    /v1/reader/documents/{document_id}/assistant
member  GET     /v1/reader/assistant-jobs
member  GET     /v1/reader/assistant-jobs/{job_id}
member  DELETE  /v1/reader/assistant-jobs/{job_id}
member  GET     /v1/reader/documents/{document_id}/parts

member  WS      /v1/realtime
member  GET     /v1/audio/stream
member  WS      /v1/audio/stream
member  POST    /v1/audio/transcriptions
member  POST    /v1/audio/translations

member  POST    /api/voices/library
member  GET     /api/voices/library
member  GET     /api/voices/library-config
admin   GET     /api/server/certificate
admin   PUT     /api/server/certificate
admin   DELETE  /api/server/certificate
admin   GET     /api/voices/library-shared
admin   DELETE  /api/voices/library-shared/{name}
member  GET     /api/voices/library/{name}
member  GET     /api/voices/library/{name}/audio
member  PATCH   /api/voices/library/{name}
member  DELETE  /api/voices/library/{name}
member  GET     /api/voice-presets
member  POST    /api/voices/identities
member  GET     /api/voices/identities
member  PATCH   /api/voices/identities/{identity_id}
member  DELETE  /api/voices/identities/{identity_id}
member  POST    /api/voices/designed
member  PUT     /api/voices/designed/{identity_id}
member  POST    /api/voices/identities/{identity_id}/realizations
member  PUT     /api/voices/identities/{identity_id}/realizations/{model:path}
member  DELETE  /api/voices/identities/{identity_id}/realizations/{model:path}
member  POST    /api/profiles
member  GET     /api/profiles
member  GET     /api/profiles/{profile_id}
member  GET     /api/profiles/{profile_id}/resolve
member  PUT     /api/profiles/{profile_id}
member  DELETE  /api/profiles/{profile_id}
member  POST    /api/profiles/{profile_id}/default
member  GET     /api/history
member  DELETE  /api/history/{entry_id}
member  DELETE  /api/history
member  POST    /api/conversations
member  GET     /api/conversations
member  GET     /api/conversations/{conversation_id}
member  POST    /api/conversations/{conversation_id}/turns
member  POST    /api/conversations/{conversation_id}/turns/{turn_id}/move
member  DELETE  /api/conversations/{conversation_id}/turns/{turn_id}
member  POST    /api/conversations/{conversation_id}/render
member  GET     /api/conversations/{conversation_id}/audio
member  DELETE  /api/conversations/{conversation_id}
member  POST    /api/composer/render
member  GET     /api/composer/renders
member  GET     /api/composer/render/{composition_id}/audio
member  DELETE  /api/composer/render/{composition_id}

member  GET     /api/tts/capabilities
member  POST    /v1/audio/speech
member  GET     /v1/audio/speech/stream
member  WS      /v1/audio/speech/stream
admin   POST    /v1/audio/models/load
admin   POST    /v1/audio/models/unload
member  GET     /v1/audio/models
member  GET     /v1/audio/voices
member  POST    /api/voices/design
member  POST    /v1/audio/speech/clone
"""

ROUTE_POLICIES: dict[tuple[str, str], str] = {}
for _line in _TABLE.strip().splitlines():
    if _line.strip():
        _policy, _method, _path = _line.split()
        assert _policy in POLICIES, _line
        ROUTE_POLICIES[(_method, _path)] = _policy

# Mounted folders: the web UI's files.
PUBLIC_MOUNTS = frozenset({"/static"})


def declared_policy(method: str, path: str) -> str | None:
    """The listed policy of a route, or None. HEAD falls back to the route's GET."""
    policy = ROUTE_POLICIES.get((method, path))
    if policy is None and method == "HEAD":
        policy = ROUTE_POLICIES.get(("GET", path))
    return policy


def route_policy(scope: Scope) -> str:
    """The policy of the route the request will reach. A request no route takes (a 404 or 405) needs a signed-in
    account; a route that isn't listed is admin-only."""
    router = getattr(scope.get("app"), "router", None)
    for route in getattr(router, "routes", ()):
        match, _ = route.matches(scope)
        if match is not Match.FULL:
            continue
        if isinstance(route, Mount):
            return PUBLIC if route.path in PUBLIC_MOUNTS else MEMBER
        method = "WS" if scope["type"] == "websocket" else scope["method"]
        return declared_policy(method, getattr(route, "path", "")) or ADMIN
    return MEMBER
