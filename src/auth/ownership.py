"""Whose data a piece of work reads and writes.

Every stored object belongs to one account, and the stores filter by it themselves: they read the owner here, so a
route never filters by hand. In a request it is the signed-in account (SecurityMiddleware sets it); background work
that runs for an account (a Reader render, a book job) runs inside ``acting_as(user_id, role)``, with the account's
role, so a member's limits hold there too. With no owner, a store refuses with NoOwnerError instead of reading
everyone's data, and so it does for a deleted account's id (``retire``): a request still running when its account
was deleted saves nothing more.

``LEGACY_OWNER`` marks rows and files made before accounts existed, until startup gives them to the first admin
(``src.main.claim_legacy_data``). ``SHARED`` (no owner) marks the presets imported from TTS_VOICES_CONFIG and their
named voices: everyone may use them, nobody may change them.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from src.auth.core import Identity, current_identity

logger = logging.getLogger(__name__)

LEGACY_OWNER = -1
SHARED = None

_acting: ContextVar[int | None] = ContextVar("os_acting_owner", default=None)


class NoOwnerError(RuntimeError):
    """Per-account data was asked for with no account to answer for."""

    def __init__(self) -> None:
        super().__init__("No account owns this work")


class SharedReadOnlyError(Exception):
    """A change to a shared (imported) preset or named voice: answered 403 ``shared_read_only``."""

    code = "shared_read_only"


def current_owner() -> int | None:
    """The signed-in account of the request, else the account ``acting_as`` names, else None."""
    identity = current_identity.get()
    if identity is not None and identity.user_id is not None:
        return identity.user_id
    return _acting.get()


def current_role() -> str:
    """The role of the account the work is for: the request's, or the one ``acting_as`` was given; "member" with
    neither."""
    identity = current_identity.get()
    return identity.role if identity is not None else "member"


def owner_id() -> int:
    """The current owner; NoOwnerError with none, or with a deleted account's."""
    owner = current_owner()
    if owner is None or owner in _retired:
        raise NoOwnerError()
    return owner


@contextmanager
def acting_as(user_id: int | None, role: str = "member") -> Iterator[None]:
    """Run the block for ``user_id`` with ``role``: work started by one account and run outside its request. None
    runs it for no account (the server's own)."""
    acting = _acting.set(user_id)
    identity = current_identity.set(
        None if user_id is None else Identity(user_id=user_id, username="", role=role, via="background"))
    try:
        yield
    finally:
        current_identity.reset(identity)
        _acting.reset(acting)


# The ids of deleted accounts (auth.db's retired_user_ids): owner_id() refuses them.
_retired: set[int] = set()


def retire(user_ids) -> None:
    _retired.update(int(user_id) for user_id in user_ids)


# What deleting an account removes: each store's remover, registered by the app (src/main.py), called with the id.
_removers: list[Callable[[int], int | None]] = []


def on_account_removed(remover: Callable[[int], int | None]) -> Callable[[int], int | None]:
    _removers.append(remover)
    return remover


def remove_account_data(user_id: int) -> int:
    """Delete everything ``user_id`` saved (its account was deleted): its id is retired first, so nothing is saved
    under it meanwhile. A remover that fails is logged, and the others still run. Returns how many items the removers
    said they removed."""
    retire([user_id])
    removed = 0
    for remover in list(_removers):
        try:
            removed += remover(user_id) or 0
        except Exception:  # noqa: BLE001 - one store's failure must not keep the rest
            logger.exception("Removing a deleted account's data failed in %s", getattr(remover, "__name__", remover))
    return removed
