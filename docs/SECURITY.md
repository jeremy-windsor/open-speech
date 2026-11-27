# Security

Signing in is always required: every request but the public paths needs a signed-in account (the web app's session
cookie) or an API token. Open Speech's browser-side defaults are locked down too. A deployment reached by IP address,
`localhost`, or a LAN name works without changing any security setting. A public name, a reverse proxy, a page on
another site, or an iframe needs one of the opt-outs below. The Wyoming port is separate and has no authentication;
see [Wyoming](API.md#wyoming).

- [Accounts](#accounts), [Two-step sign-in](#two-step-sign-in), [API tokens](#api-tokens), [Host names](#host-names),
  [Browser origins](#browser-origins),
  [Reverse proxies](#reverse-proxies), [Security headers](#security-headers), [Rate limiting](#rate-limiting),
  [TLS certificates](#tls-certificates)
- The AI assistant's own rules: [Security and privacy](AI-ASSISTANT.md#security-and-privacy)

## Accounts

The web app shows a sign-in screen. The public paths are `/health`, `/openapi.json`, `/web` and its files, signed
Reader audio links, `POST /api/auth/login`, the second step (`POST /api/auth/second-step` and its passkey options),
`POST /api/auth/logout` and `GET /api/auth/me`; anything else answers
`401` with code `login_required` until you sign in. `OS_API_KEY` is no longer used: a server that still has it set
logs a warning at startup and accepts the key nowhere.

- **The first admin.** On the first start with no account, the server creates `admin` with the
  password `admin`. Until it is changed, that password works only from this machine or the local network
  (loopback, `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, link-local, IPv6 `fc00::/7`) and only for a request
  that came straight to the server: with `OS_TRUST_PROXY=true`, or with any forwarding header (`X-Forwarded-For`,
  `X-Forwarded-Proto`, `X-Forwarded-Host`, `Forwarded`, `X-Real-IP`, `CF-Connecting-IP`, `True-Client-IP`,
  `X-Client-IP`), it gets the same `401` as a wrong password and the server logs a warning. It also needs the page
  to name the server by an IP address, `localhost`, a `.local` name or a one-word name, and it works only for 24 hours
  after the first start; after that, set a password with `reset-password` (below). Sign in from the LAN and choose a
  new password before you put a proxy in front. Docker Desktop and a router's port forward make every client look
  local: there the host-name and 24-hour rules are what keep the default password from working for long.
- **A forced password change.** The first admin, and an account whose password an admin set, must choose a new
  password before anything else works: other routes answer `403` with code `password_change_required`.
- **From the shell.** `python -m src.auth create-admin [--username NAME]` creates an admin and
  `python -m src.auth reset-password NAME` sets a new password, signs that account out everywhere and revokes its
  API tokens; both ask for
  the password and never take it on the command line. In Docker, run them as the server's user, so the file stays
  its own: `docker compose exec -u openspeech open-speech python -m src.auth reset-password admin`.
- **Passwords** have 12 to 128 characters of any kind and can't be a common one or the user name. They are stored
  as Argon2id hashes in `auth.db` (`OS_AUTH_DB_PATH`, mode `0600`), with sessions as SHA-256 hashes: the file holds
  no password or working session.
- **Sessions.** Signing in sets `__Host-os_session` (`Secure`, `HttpOnly`, `SameSite=Strict`, `Path=/`), a new one at
  each sign-in. It ends at sign-out, after `OS_SESSION_IDLE_DAYS` unused, `OS_SESSION_MAX_DAYS` after it began, and
  when the password changes (your other sessions) or an admin disables the account or sets its password. A WebSocket
  that is open when its session or API token ends, or when its account is disabled, deleted or given another role,
  is closed with `4001` within about 10 seconds. A session is only issued over HTTPS, or over plain HTTP to
  `localhost`; behind a TLS proxy with `OS_SSL_ENABLED=false`, set `OS_TRUST_PROXY=true` so the server reads
  `X-Forwarded-Proto`.
- **Cross-site requests.** A change (`POST`, `PUT`, `PATCH`, `DELETE`) sent with the session cookie must carry this
  server's own `Origin` (its scheme, host and port) or `Sec-Fetch-Site: same-origin`, or it gets `403`; a read from another site's page counts as
  signed out, and a WebSocket with the cookie needs this server's own `Origin`. `OS_CORS_ORIGINS` and
  `OS_WS_ALLOWED_ORIGINS` never apply to the cookie, only to requests that send an API token.
- **Roles.** A `member` speaks, transcribes, reads, talks, keeps its own recordings, voices, presets, History,
  conversations, mixes, Reader documents and jobs, and picks which of the saved AI assistants it uses. An `admin`
  also loads, downloads and deletes models, adds, changes and checks the AI connection and the saved assistants,
  changes the AI presets, and manages users; a member gets `403` with code `admin_required` there. A member sees only
  the name, host and model of an AI assistant, never its URL, key or extra body (the `.env` ones included), and no
  route a member can call takes an address for the server to contact. A member may use `STT_MODEL`,
  `STT_TRANSLATE_MODEL`, `TTS_MODEL` and models already downloaded or loaded, also in work that runs for it in the
  background (a Reader render, a book job); any other gets `403` with code `model_not_available`, or an `error`
  event with that code on the Live Reader and realtime WebSockets.
  `OS_ASSISTANT_CONNECTION_LOCKED=true` keeps the AI connection in `.env` for admins too. Every route has a declared
  policy; one with none is admin-only.
- **Every account's data is its own.** Each account sees and uses only what it saved, admins too: an admin manages
  accounts, models and server settings, not other people's data. Another account's item answers `404`, by id in a
  path or in a body (a Composer track, an Ask AI input, a named voice or a recording in speech, Live Reader and
  realtime). Names are unique per account; `OS_VOICE_LIBRARY_MAX_COUNT`, `OS_HISTORY_MAX_ENTRIES` and
  `OS_BATCH_MAX_PENDING` count per account, and the speech cache (`TTS_CACHE_ENABLED`) keeps each account's own: one
  account's cached speech is never served to another. The presets imported from `TTS_VOICES_CONFIG` (or the
  built-in ones) and their named voices are shared: everyone can use them, nobody can change them
  (`403 shared_read_only`), an admin can delete one, and a recording one of them names can be shared (below).
  Models, the AI assistants and the single server-wide slots (the Live Reader connections, the book-job runner,
  the realtime cap) stay shared: a request while one is full waits its turn or gets a busy answer that names
  no one, and the Reader and the book-job runner take each account's next part in turn. A signed Reader audio link
  names its account and serves only that account's audio. What was saved before accounts belongs to the first admin
  (the oldest admin account) from the first start with accounts; startup logs what moved.
- **Shared recordings.** A recording is shared only if it was saved before accounts (in the voice library's own
  folder) and a shared preset, a shared named voice or `TTS_VOICES_CONFIG` names it: the first start with accounts
  copies each such one, once, to the library's `shared/` folder and logs its name. A recording any account saves is
  never shared. Every account can use a shared recording, read its transcript and play it, and none can change it.
  Admins list them with `GET /api/voices/library-shared` and remove one with
  `DELETE /api/voices/library-shared/{name}`; the first admin's own copy stays.
- **Deleting an account** in Settings › Users deletes everything it saved, after a confirm that says so. To keep the
  data, disable the account instead. An account's id is never given to a new one, and is refused from then on: a
  request still running saves nothing more under it, and startup deletes anything a deleted account left behind.
- **Throttling.** `OS_AUTH_FAILURE_LIMIT` failed sign-ins for one name from one address within 60 s refuse that name
  from there for 60 s (`429`, code `auth_locked`); ten times as many from one address, whatever the names, refuse the
  address. Wrong API tokens and tickets count the same way, and are refused while their address is. A signed-in
  session, a valid token and a valid ticket are never held up by either. Behind a reverse proxy set
  `OS_TRUST_PROXY=true`, so each client's own address counts; `OS_AUTH_FAILURE_LIMIT=0` turns the address limits off.
  A name also waits after three failures in a row from one address, 1 s, then 2, 4 and so on up to 60 s (`429`, code
  `login_delayed`); it is a delay, never a lock, it holds up only that address, and a success resets it. An unknown
  name gets the same answer and the same wait as a wrong password. Past 100 failures for one name within an hour,
  from any addresses, the server logs a warning and each try for that name waits up to 5 s.
- **Known browsers.** A browser that signed in to an account before skips that account's 5 s wait, so guesses from
  many addresses can't keep it out; it still meets its own address's delay and limits, and the second step. It is
  marked by the `__Host-os_device` cookie (`Secure`, `HttpOnly`, `SameSite=Strict`), which holds a random token for
  each account that signed in on that browser (up to 10), new at each of its sign-ins; `auth.db` keeps each only as
  its SHA-256, with its account, so one account's token never stands for another. At most 20 per account (the least
  recently used goes), forgotten after a year unused. Someone who uses the same browser profile can copy an
  account's current token from its cookies until that account signs in there again; it spares them only that
  account's 5 s wait. **Settings › Account › Signed-in devices** lists them with **Forget**. **Sign out everywhere
  else** and changing your own password forget your other known browsers; a new password set by an admin or
  `python -m src.auth reset-password`, disabling the account, an admin's reset of two-step sign-in and deleting the
  account forget all of them.
- **Checks at a time.** One sign-in per name (and one more from its known browsers), and two per address, are
  checked at a time (`429`, code `auth_busy`), and past a short queue of password checks
  the server answers `503` (`auth_busy`, `Retry-After: 1`). A few addresses that keep sending sign-ins can keep that
  queue full for a while, so others' sign-ins get `503` until they stop; sessions and API tokens already in use are
  not affected.
- **Re-entering the password.** Managing users and making an API token ask for the password again (`403`, code
  `reauth_required`; `POST /api/auth/reauth`) when it was last entered over 15 minutes ago; with two-step sign-in
  on, also a second step. Both need a signed-in
  browser: an API token, an admin's included, can't add, change or delete accounts or revoke another account's
  tokens (`403`, code `session_required`).
- **Signing out** in the web app also clears what the browser kept for the person: the Speak draft and setup,
  favorites, the Reader's voice and speed, Talk's and Ask AI's choices with the recent questions, and words to
  expect.

## Two-step sign-in

Two-step sign-in is off for every account until that account turns it on in **Settings › Account › Two-step
sign-in**. Then a sign-in needs the password and one more step: a code from an authenticator app, a passkey, or a
recovery code. API tokens skip it (they are made from a signed-in session), so tokens are the way for scripts.

- **Authenticator app (TOTP).** RFC 6238: SHA-1, 6 digits, 30-second steps, one step either side accepted. Setting
  it up shows a QR code and the key as text; it is on once one code from the app is confirmed. Each code works once:
  a code, or an earlier one, that was already accepted gets `401` with code `code_used`. The app's secret is stored
  encrypted (AES-256-GCM) with a random key in `OS_AUTH_KEY_PATH` (by default `auth.key` beside `auth.db`; mode
  `0600`, made once on first use and never replaced; a write that fails leaves no file), bound to its account, and
  never shown again. On Linux and other POSIX systems a key file other users can read or write, or that another user
  owns, is refused: authenticator codes then answer `503` (code `key_unavailable`) and count as no wrong code, while
  recovery codes and passkeys still work. The Docker image gives the key to `openspeech` with mode `0600` at each
  start (a key restored onto a data folder mounted from Windows shows up as root's with mode `777`), only when it is a
  regular file with one link and never through a symbolic link; elsewhere repair
  it with `chown openspeech: <key> && chmod 600 <key>`, naming the server's user. A copy of
  `auth.db` alone reveals no secret; anyone who can read both files as the server's user can, so a backup of the
  data folder that holds `auth.key` is as sensitive as the codes themselves: keep it private, or set
  `OS_AUTH_KEY_PATH` outside that folder. If `auth.key` is lost, authenticator codes stop
  working: sign in with a recovery code or a passkey, or have an admin reset two-step sign-in.
- **Recovery codes.** Turning two-step sign-in on shows 10 recovery codes once, to copy or download as text. Each
  works once; only its SHA-256 is kept. Signing in with one says how many are left. **New recovery codes** asks for
  the password and replaces the old ones.
- **Passkeys** (WebAuthn, such as a security key, a phone or a computer) are a second step after the password, not a
  way to sign in without it. Add several, rename and delete them; the only second step can't be deleted (turn
  two-step sign-in off instead). The relying party is the host name the browser asked for, so a passkey works only on
  the host name it was added on. Browsers offer passkeys only over HTTPS with a trusted certificate on a host name
  (or `localhost`): not on an IP address and not on a page with a certificate warning, where the web app says so and
  offers the code instead. Behind a reverse proxy, `X-Forwarded-Host` and `X-Forwarded-Proto` count only with
  `OS_TRUST_PROXY=true`. A challenge works once, for 3 minutes, for the sign-in or session it was made for, and the
  browser's origin and relying party must match exactly.
- **Signing in.** After the right password, an account with two-step sign-in gets no session: the answer is
  `{second_step_required: true, methods}` and a pending sign-in in its own cookie, `__Host-os_signin` (`Secure`,
  `HttpOnly`, `SameSite=Strict`, 5 minutes). No other route and no WebSocket accepts it. The second step must come
  from this server's own page, works once, and the pending sign-in ends after 5 wrong answers (and when the
  password is changed or set by an admin); an account keeps at most 5 from browsers that signed in to it before and
  5 from others, so another browser with the password can't end yours. Wrong codes count like wrong passwords, per
  address and account name (the same delay and `OS_AUTH_FAILURE_LIMIT`), in counters of their own that a password
  try can't add to. Past 10 wrong authenticator codes for one account within an hour, from any addresses, its
  authenticator codes are refused for an hour (`429`, code `totp_locked`), logged with a warning; recovery codes
  and passkeys still work then. The account's next sign-in says once that someone entered wrong two-step codes.
  Apart from that hour, another address's guesses never keep you out. The first admin's rules apply to the password
  step as before.
- **Turning it on** (the first authenticator app or passkey) needs the password, and signs your other devices out;
  your API tokens keep working, so review them then. With two-step sign-in on, **setting up an authenticator app**,
  **adding a passkey**, **new recovery codes** and **turning it off** each need the password and a code, a recovery
  code or a passkey. Turning it off removes the app, the passkeys and the recovery codes. A password change with
  two-step sign-in on doesn't count as entering the password again.
- **An admin's reset.** In **Settings › Users**, an admin can reset another account's two-step sign-in (a lost phone
  or key) from a signed-in browser with a recent password and second step. It turns it off, signs that account out
  everywhere and is logged; that account's API tokens keep working. A sole admin who lost every second step (or
  `auth.key`) makes another admin from the shell with `python -m src.auth create-admin` and resets it there;
  `python -m src.auth reset-password NAME` sets a new password.

## API tokens

Scripts, the SDKs, Home Assistant and AI integrations send an API token: make one in **Settings › Account › API
tokens** (a name, and an expiry if you like), copy it at once, as it is shown only then, and send it as
`Authorization: Bearer TOKEN` (the scheme is case-insensitive; a header with another scheme, such as a reverse
proxy's `Basic` credentials, is ignored). A token acts as the account that made it, with its
role; a disabled account's tokens stop working. A token needs no second step, also for an account with
[two-step sign-in](#two-step-sign-in).

```bash
curl -sk https://localhost:8100/health  # public liveness check
curl -sk -H "Authorization: Bearer $OPEN_SPEECH_TOKEN" https://localhost:8100/v1/models
```

- Only the token's SHA-256 and its first characters (`os_` and 8 more, to tell tokens apart) are kept. The list
  shows its name, those characters, when it was made, last used (written at most once a minute) and when it
  expires. Revoke one there; an admin can revoke anyone's in **Settings › Users**. A new password set by an admin or
  with `reset-password` revokes all of that account's tokens.
- A revoked, expired or unknown token gets `401`, and a WebSocket with one is closed with `4001`.
- WebSocket clients that can set headers send the same header. Those that can't call `POST /api/auth/ws-ticket`
  with the token and connect with `?ticket=TICKET`; a ticket works for one connection within 60 seconds (see
  [Authentication](API.md#authentication)). The web app needs neither: its cookie goes with the handshake. Open
  Speech's own log shows the values of `api_key`, `ticket`, `exp` and `sig` in a query string as `***`.

## Host names

Every HTTP request and WebSocket handshake must name an accepted host in its `Host` header, which
blocks DNS rebinding attacks from web pages. Accepted without configuration:

- IP addresses, and names without a dot (`lan-box`, `localhost`)
- `*.localhost`, `*.local`, `*.lan`, `*.home.arpa`, and `*.internal`
- the server's own hostname and FQDN (inside Docker, the container's)

Any other name gets `400 Host not allowed. Add it to OS_ALLOWED_HOSTS on the server.` until you list
it in `OS_ALLOWED_HOSTS`, a comma-separated list. `*.example.com` matches subdomains of `example.com`
but not `example.com` itself, and `*` turns the check off. Router names that end in `.fritz.box`,
`.localdomain`, or `.home` need listing too:

```bash
OS_ALLOWED_HOSTS=speech.example.com,*.fritz.box,*.localdomain,*.home
```

A malformed `Host` header (one with a path, `?`, `#`, `@`, or spaces, a port above 65535, or a request
with two `Host` lines) gets `400 Invalid Host header`. The first refused name is logged once with a
hint about `OS_ALLOWED_HOSTS`.

## Browser origins

- **CORS.** `OS_CORS_ORIGINS` is empty by default, so the server sends no CORS headers and only its own
  pages can read API responses. A comma-separated list of origins gets CORS headers, with
  credentials, and may send writes; `*` sends CORS headers to any origin, without credentials. The
  answer to an unexpected server error (`500`, code `internal_error`) carries the same headers, so the page
  can read it.
- **Cross-site write guard.** A `POST`, `PUT`, `PATCH`, or `DELETE` whose `Origin` is neither this
  server's own (the same host and port as the `Host` header) nor listed in `OS_CORS_ORIGINS` gets
  `403`. So does `Origin: null`, and a request without an `Origin` that sends
  `Sec-Fetch-Site: cross-site`. Other requests without an `Origin`, such as SDK and curl calls, are not
  affected. `OS_CORS_ORIGINS=*` lets every origin through the guard.
- **WebSockets.** `OS_WS_ALLOWED_ORIGINS` is empty by default, which accepts only this server's own
  pages. List other origins to accept them too, or set `*` for any. Clients that send no `Origin`
  (SDKs, Home Assistant, CLI tools) are always accepted. A refused page's socket is opened and closed at once
  with `1008` ([Refused WebSockets](API.md#refused-websockets)). A page on another origin that uses an API token also
  needs that origin in `OS_CORS_ORIGINS`:
  its `POST /api/auth/ws-ticket` is a cross-site write, and without CORS it cannot read the ticket.
- **Wildcards.** `OS_CORS_ORIGINS=*` lets any web page send requests with an API token it holds and read the
  answers, `OS_WS_ALLOWED_ORIGINS=*` lets it open WebSockets with one, and `OS_ALLOWED_HOSTS=*` turns the DNS
  rebinding check off. None of them lets a page use your sign-in: the session cookie is refused for other sites.

```bash
OS_CORS_ORIGINS=https://myapp.com,https://staging.myapp.com
OS_WS_ALLOWED_ORIGINS=https://myapp.com,https://staging.myapp.com
```

## Reverse proxies

1. Point the proxy at `https://HOST:8100`. Open Speech serves HTTPS with a self-signed certificate by
   default, so turn off the proxy's certificate verification for this upstream, or give Open Speech a
   certificate the proxy trusts (see [TLS certificates](#tls-certificates)). When only the proxy can
   reach Open Speech, `OS_SSL_ENABLED=false` serves plain HTTP to it instead.
2. Pass the client's `Host` header through to Open Speech, port included, and list the public name in
   `OS_ALLOWED_HOSTS`. nginx sends the upstream's name by default; set
   `proxy_set_header Host $http_host;`. nginx's `$host` drops the port, so it works only when the
   proxy listens on the default port (443 or 80). The same-origin checks compare the host and port of
   the browser's `Origin` with `Host`.
3. If the proxy rewrites `Host` instead, same-origin checks no longer match the browser's `Origin`, and the
   signed-in web app's changes and WebSockets are refused: the session cookie is accepted only from this server's
   own origin, whatever the lists below say. Pass `Host` through for the web app. For pages that send an API
   token, list the public origin, such as `https://speech.example.com`, in both `OS_CORS_ORIGINS` and
   `OS_WS_ALLOWED_ORIGINS`.
4. Set `OS_TRUST_PROXY=true`, so rate limits and the failed-sign-in lockout see each client's own address
   from `X-Forwarded-For`. The client is the entry `OS_TRUSTED_PROXY_HOPS` (default `1`) from the right,
   counting every `X-Forwarded-For` line; raise it when several proxies each append an entry. Leave
   `OS_TRUST_PROXY=false` when clients can reach Open Speech directly, because they could forge the
   header.
5. With [accounts](#accounts), change the first admin's password from the LAN first: its default password is
   refused through a proxy.

## Security headers

With `OS_SECURITY_HEADERS=true` (the default), every HTTP response carries
`X-Content-Type-Options: nosniff`, `Referrer-Policy: same-origin`, `X-Frame-Options: DENY`,
`Cross-Origin-Opener-Policy: same-origin`, and
`Permissions-Policy: microphone=(self), camera=(), geolocation=()`. HTML from `/web` and `/static` also
gets a strict `Content-Security-Policy` (`script-src 'self'`, `frame-ancestors 'none'`); `/docs` and
`/redoc` do not. To embed the web UI in an iframe, such as a Home Assistant webpage panel, set
`OS_SECURITY_HEADERS=false`, which turns all of these headers off.

`/docs` and `/redoc` are off unless `OS_API_DOCS=true`. FastAPI's Swagger UI and ReDoc pages load their
scripts from a CDN, unpinned, on the server's own origin, where you are signed in, so a compromised CDN could act as
you. Turn them on only where that is acceptable, such as a trusted LAN.

## Rate limiting

```bash
# Requests per minute per client address; 0 = off
OS_RATE_LIMIT=60
OS_RATE_LIMIT_BURST=10
```

WebSocket handshakes share the per-address bucket with HTTP requests. A limited request gets `429` with
`Retry-After`, and responses carry `X-RateLimit-Limit` and `X-RateLimit-Remaining`. Request bodies are
limited separately; see [Upload and body limits](API.md#upload-and-body-limits).

## TLS certificates

An admin can give the server a certificate of its own in **Settings › Server › HTTPS certificate**, or with
`PUT /api/server/certificate` (the certificate with its chain and the private key, both PEM): the server checks that the
key is the certificate's, is RSA or ECDSA (P-256, P-384, P-521) and has no passphrase, and that the certificate is
in its validity period, keeps both beside the self-signed pair (the key with mode `600`, never returned) and serves
the new certificate to new connections at once, with no restart. `DELETE /api/server/certificate` goes back to the
self-signed one. A renewal job can send the new pair with an admin's API token. If the stored pair can no longer be
loaded at a start, the server logs an error, serves the self-signed one and says so in Settings. The server issues
no TLS session tickets, so a returning client gets the certificate in use too. With `OS_SSL_CERTFILE` and
`OS_SSL_KEYFILE` set, the certificate is `.env`'s: Settings shows it and changes nothing.

```bash
# Your own certificate: set both, to files that exist
OS_SSL_CERTFILE=/certs/cert.pem
OS_SSL_KEYFILE=/certs/key.pem

# Extra SANs for the generated self-signed certificate
OS_TLS_EXTRA_SANS=192.0.2.24,openspeech.local
```

- With neither set, Open Speech generates a self-signed pair in `/var/lib/open-speech/certs`, valid
  for 365 days for `localhost`, `127.0.0.1`, `0.0.0.0`, and the `OS_TLS_EXTRA_SANS` entries. At
  startup it generates a new pair once the certificate expires within 30 days. Clients that trusted
  the old certificate must then trust the new one.
- Set `OS_SSL_CERTFILE` and `OS_SSL_KEYFILE` together. Open Speech never replaces your own files or
  changes their permissions. When neither file exists, it generates a self-signed pair at those paths.
  When only one of them exists, startup stops with an error rather than overwrite it.
- The SANs are read only when a pair is generated. If you change `OS_TLS_EXTRA_SANS` after a cert has
  been generated, remove the generated cert and key so Open Speech can generate them again. With the
  checked-in Compose files, that usually means removing the project's `ssl-certs` Docker volume.
