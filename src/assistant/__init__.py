"""The AI assistant: Open Speech sends text to a local OpenAI-compatible AI server (such as a llama.cpp server on your network), waits for the
whole reply, and speaks or saves it.

One client per saved assistant. The assistants are the server's (admins define them), and each account uses the one
it picked (``src/assistant/connection.py``): each account has its own clients, its shared client being its active
assistant's (``.env``'s with none saved), built on its first use, and the functions below work on the current
account's. With no account (startup) they work on the server's own: ``lifespan()`` in ``src/main.py`` builds the
default assistant's when the assistant is on and calls ``set_client``; at shutdown it calls
``close_client()``, which runs the ``on_close`` callbacks and then closes every client. The realtime route and the
Reader's job runner call ``get_client()`` (None when the assistant is off) and register their own shutdown with
``on_close``. ``get_client(assistant_id)`` is that assistant's client, built on first use; for one that has been
deleted it is ``DELETED``, whose requests fail as ``assistant_unreachable``, so work tied to it never goes to another
server.

The connections (the server's URL, key, model and the rest) start from ``.env`` and are saved as assistants
(``src/assistant/connection.py``). A change calls ``rebuild_client()``, which brings every account's clients up to
date: a changed or deleted assistant's client is retired. A request it already started finishes on it, a later
request made through it goes to that assistant's current client (and fails once it is deleted), and it closes once
its requests end, or after their timeout. Making
another assistant active keeps the old one's client for the requests that use it, so a job finishes on the assistant
it started with.

Public names: ``get_client``, ``set_client``, ``on_close``, ``close_client``, ``build_client``, ``rebuild_client``,
``AssistantClient``, ``AssistantReply``, ``AssistantError``, ``ERROR_SENTENCES``, ``Conversation``,
``EffectiveSettings`` and ``speakable_segments``; ``presets.effective``, ``prompts.render``,
``prompts.messages_for`` and ``connection.effective``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from src.assistant import connection
from src.assistant.client import AssistantClient, AssistantReply
from src.assistant.conversation import Conversation
from src.assistant.errors import ASSISTANT_UNREACHABLE, ERROR_CODES, ERROR_SENTENCES, AssistantError
from src.assistant.presets import EffectiveSettings
from src.assistant.speech import speakable_segments
from src.auth.ownership import acting_as, current_owner

__all__ = [
    "ERROR_CODES",
    "ERROR_SENTENCES",
    "AssistantClient",
    "AssistantError",
    "AssistantReply",
    "Conversation",
    "EffectiveSettings",
    "UnavailableAssistant",
    "build_client",
    "close_client",
    "connection",
    "get_client",
    "on_close",
    "rebuild_client",
    "set_client",
    "speakable_segments",
]

logger = logging.getLogger(__name__)

class _Clients:
    """One account's clients."""

    __slots__ = ("client", "client_id", "others", "ready")

    def __init__(self) -> None:
        self.client: AssistantClient | None = None
        # The assistant the shared client is for: "" for .env alone, None when not known (a client given to
        # set_client).
        self.client_id: str | None = None
        # The clients of the account's other saved assistants: id -> client.
        self.others: dict[str, AssistantClient] = {}
        self.ready = False   # the shared client was built, or given to set_client


# owner (None: no account) -> its clients
_accounts: dict[int | None, _Clients] = {}
# The event loop the clients run on (the app's), for closing a deleted account's from a worker thread.
_loop: asyncio.AbstractEventLoop | None = None
# Whether the clients are in use (set_client or a rebuild since the last close_client): only then is an account's
# shared client built on its first use.
_started = False


def _clients(*, build: bool = True) -> _Clients:
    """The current account's clients; with ``build``, its shared client built on first use."""
    owner = current_owner()
    clients = _accounts.get(owner)
    if clients is None:
        clients = _accounts[owner] = _Clients()
    if build and not clients.ready and _started:
        current = connection.effective()
        active = connection.active_id() or ""
        clients.client = _tag(build_client(current), active) if current.url else None
        clients.client_id = active
        clients.ready = True
    return clients


def __getattr__(name: str):
    # The current account's clients by their old module names (tests read them).
    if name == "_client":
        return _clients().client
    if name == "_client_id":
        return _clients().client_id
    if name == "_others":
        return _clients().others
    raise AttributeError(name)


_close_callbacks: list[Callable[[], Awaitable[None]]] = []
# Replaced clients still finishing a request: closer task -> client.
_retiring: dict[asyncio.Task, AssistantClient] = {}


class UnavailableAssistant:
    """A client whose requests fail as ``assistant_unreachable`` with ``message``: a deleted saved assistant's (work
    tied to it fails instead of going to another server), or one with no server URL."""

    stream = False
    busy = False
    retired = False
    is_closed = False
    assistant_id = ""

    def __init__(self, message: str) -> None:
        self.message = message

    async def reply(self, messages, settings):
        raise AssistantError(self.message, ASSISTANT_UNREACHABLE)

    async def stream_reply(self, messages, settings, on_piece):
        raise AssistantError(self.message, ASSISTANT_UNREACHABLE)

    async def aclose(self) -> None:
        pass


DELETED = UnavailableAssistant("That AI assistant was deleted")
NO_SERVER = UnavailableAssistant("The AI assistant has no server URL in its settings")
# rebuild_client's lock and the loop it belongs to.
_rebuild_lock: tuple[asyncio.AbstractEventLoop, asyncio.Lock] | None = None


def _tag(client, assistant_id: str):
    try:
        client.assistant_id = assistant_id
    except AttributeError:
        pass
    return client


def set_client(client: AssistantClient | None, *, assistant_id: str | None = None) -> None:
    """Set the current account's shared client; ``assistant_id`` is the assistant it was built for ("" for ``.env``
    alone)."""
    global _loop, _started
    try:
        _loop = asyncio.get_running_loop()
    except RuntimeError:
        pass
    _started = True
    clients = _clients(build=False)
    clients.client, clients.client_id, clients.ready = client, assistant_id, True
    if client is not None and assistant_id is not None:
        _tag(client, assistant_id)


def get_client(assistant_id: str | None = None) -> AssistantClient | None:
    """The shared client: the current one, after any rebuild. None when the assistant is off (no server URL in
    ``.env`` or saved in Settings) or not started.

    With ``assistant_id`` (an id or a name), that saved assistant's client, built on first use: the shared one when
    it was built for that assistant, ``DELETED`` (whose requests fail as ``assistant_unreachable``) when there is no
    such assistant, and None when it has no URL."""
    clients = _clients()
    if not assistant_id:
        return clients.client
    key = connection.resolve_id(assistant_id)
    if key is None:
        return DELETED
    if key == clients.client_id or (clients.client_id is None and key == connection.active_id()):
        return clients.client
    client = clients.others.get(key)
    if client is None:
        current = connection.effective(assistant_id=key)
        if not current.url:
            return None
        client = clients.others[key] = _tag(build_client(current), key)
    return client


def on_close(callback: Callable[[], Awaitable[None]]) -> Callable[[], Awaitable[None]]:
    """Run ``callback`` (an async function with no arguments) at shutdown, before the client closes. A rebuild
    doesn't run it."""
    _close_callbacks.append(callback)
    return callback


def build_client(conn: connection.Connection) -> AssistantClient:
    """A new client for a connection with a URL. ``rebuild_client`` and the connection check build theirs here
    (tests replace it to give them an ``httpx.MockTransport``)."""
    return AssistantClient.from_connection(conn)


async def rebuild_client(settings=None, assistant_id: str | None = None) -> AssistantClient | None:
    """Bring the clients up to date after a change: to the active assistant (without ``assistant_id``: a delete
    through ``/api/assistant/connection``, another one made active) or to the assistant ``assistant_id`` (changed or
    deleted). The current account's first, then every other account's that has clients, as their active assistant
    may have changed too (the default, or the one they picked was deleted). Returns the current account's shared
    client.

    A changed or deleted assistant's client is retired: a request in flight on it finishes, and it closes once its
    requests end, or after their timeout. When another assistant becomes active, the shared client becomes that
    one's (None when it has no URL), and the one it replaces stays its assistant's client. The ``on_close``
    callbacks don't run."""
    global _rebuild_lock, _loop, _started
    loop = _loop = asyncio.get_running_loop()
    _started = True
    if _rebuild_lock is None or _rebuild_lock[0] is not loop:
        _rebuild_lock = (loop, asyncio.Lock())
    async with _rebuild_lock[1]:
        caller = current_owner()
        shared = await _rebuild(settings, assistant_id)
        for owner in [owner for owner in list(_accounts) if owner != caller]:
            with acting_as(owner):
                clients = _accounts.get(owner)
                if clients is None or not clients.ready:
                    continue   # built at its first use
                unchanged = clients.client_id == (connection.active_id(settings) or "")
                if assistant_id is None and unchanged and set(clients.others) <= set(connection.assistant_ids(settings)):
                    continue   # its assistant in use is still the one it has
                await _rebuild(settings, assistant_id)
        return shared


async def _rebuild(settings, assistant_id: str | None) -> AssistantClient | None:
    clients = _clients(build=False)
    others = clients.others
    active = connection.active_id(settings) or ""
    existing = set(connection.assistant_ids(settings))
    for key in [key for key in others if key not in existing or key == assistant_id]:
        await _retire(others.pop(key))
    if clients.ready and assistant_id not in (None, active) and clients.client_id == active:
        return clients.client
    old, old_id = clients.client, clients.client_id
    kept = others.pop(active, None) if active else None
    if kept is not None and old_id == active:
        await _retire(kept)  # built for it while the shared client was too; the shared one is rebuilt
        kept = None
    new = kept
    if new is None:
        current = connection.effective(settings)
        new = _tag(build_client(current), active) if current.url else None
    clients.client, clients.client_id, clients.ready = new, active, True
    if old is not None and old is not new:
        if old_id and old_id != active and old_id in existing and old_id != assistant_id:
            stale = others.pop(old_id, None)
            if stale is not None and stale is not old:
                await _retire(stale)
            others[old_id] = old
        else:
            await _retire(old)
    return new


def forget_account_soon(owner: int) -> None:
    """Drop a deleted account's clients; they close on the event loop that runs them, once their requests end."""
    clients = _accounts.pop(owner, None)
    if clients is None:
        return
    loop = _loop
    if loop is None or loop.is_closed():
        return
    for client in [clients.client, *clients.others.values()]:
        if client is not None:
            try:
                loop.call_soon_threadsafe(lambda old=client: loop.create_task(_retire(old)))
            except RuntimeError:  # the loop closed meanwhile
                return


async def _retire(old) -> None:
    retire = getattr(old, "retire", None)
    if retire is not None:
        retire()
    if getattr(old, "busy", False) and hasattr(old, "aclose_when_idle"):
        task = asyncio.get_running_loop().create_task(old.aclose_when_idle(), name="assistant-client-close")
        _retiring[task] = old
        task.add_done_callback(lambda done: _retiring.pop(done, None))
        return
    try:
        await old.aclose()
    except Exception:
        logger.warning("Closing the replaced AI assistant client failed", exc_info=True)


async def close_client() -> None:
    """Run the ``on_close`` callbacks in order (one that fails is logged), then close every account's clients and any
    replaced client still finishing a request."""
    global _started
    callbacks = list(_close_callbacks)
    _close_callbacks.clear()
    for callback in callbacks:
        try:
            await callback()
        except Exception:
            logger.warning("An AI assistant shutdown callback failed", exc_info=True)
    _started = False
    accounts = list(_accounts.values())
    _accounts.clear()
    others = []
    for clients in accounts:
        if clients.client is not None:
            await clients.client.aclose()
        others.extend(clients.others.values())
    for other in others:
        try:
            await other.aclose()
        except Exception:
            logger.warning("Closing an AI assistant client failed", exc_info=True)
    loop = asyncio.get_running_loop()
    retiring = list(_retiring.items())
    _retiring.clear()
    closers = [task for task, _old in retiring if task.get_loop() is loop]
    for task in closers:
        task.cancel()
    if closers:
        await asyncio.gather(*closers, return_exceptions=True)
    for _task, old in retiring:
        try:
            await old.aclose()  # also when its closer was cancelled before it started
        except Exception:
            logger.warning("Closing a replaced AI assistant client failed", exc_info=True)
