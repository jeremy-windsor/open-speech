"""Named voices and their explicit, model-specific implementations.

Each belongs to an account (``owner_id``), and names are unique per account. A shared one (no owner: made for a preset
imported from TTS_VOICES_CONFIG) is everyone's to use, nobody's to change and an admin's to delete. Every method works
for the current owner (src/auth/ownership.py): another account's voice reads as missing.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from uuid import UUID, uuid4

from src.auth.ownership import SharedReadOnlyError, current_role, owner_id
from src.storage import StudioConnection, get_db, snapshot, transaction
from src.voice_library import designed_sample_owner

VOICE_PREFIX = "voice:"


class NamedVoiceNotFoundError(KeyError):
    """Raised when the addressed named voice does not exist."""


class SampleOwnedError(ValueError):
    """Raised when a version would clone another named voice's designed sample."""


def check_reference(identity_id: str, voice: str | None, reference_audio_id: str | None) -> None:
    for name in (reference_audio_id, voice):
        owner = designed_sample_owner(name)
        if owner is not None and owner != identity_id:
            raise SampleOwnedError(f"'{name}' is another named voice's designed sample")


_VISIBLE = "(v.owner_id = ? OR v.owner_id IS NULL)"
# A voice's presets that its listing counts: the owner's own and the shared ones.
_COUNTED = "LEFT JOIN profiles p ON p.voice_identity_id = v.id AND (p.owner_id = ? OR p.owner_id IS NULL)"
_OWN_REALIZATIONS = "voice_identity_id IN (SELECT id FROM voice_identities WHERE owner_id = ?)"


class VoiceIdentityManager:
    def create(self, name: str, identity_id: str | None = None) -> dict:
        name = name.strip()
        if not name:
            raise ValueError("Voice name is required")
        identity_id = identity_id or str(uuid4())
        try:
            with transaction() as db:
                db.execute(
                    "INSERT INTO voice_identities (id, owner_id, name, created_at) VALUES (?, ?, ?, ?)",
                    (identity_id, owner_id(), name, datetime.now(UTC).isoformat()),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError("Voice name already exists") from exc
        return self.get(identity_id)

    def get(self, identity_id: str) -> dict:
        owner = owner_id()
        with snapshot() as db:
            row = db.execute(
                f"SELECT v.*, COUNT(p.id) AS preset_count FROM voice_identities v {_COUNTED} "
                f"WHERE v.id = ? AND {_VISIBLE} GROUP BY v.id",
                (owner, identity_id, owner),
            ).fetchone()
            if row is None:
                raise NamedVoiceNotFoundError("Named voice not found")
            realizations = db.execute(
                "SELECT * FROM voice_realizations WHERE voice_identity_id = ? ORDER BY model",
                (identity_id,),
            ).fetchall()
        return _identity(row, realizations)

    def own(self, identity_id: str) -> dict:
        """The owner's own voice: NamedVoiceNotFoundError for none, SharedReadOnlyError for a shared one."""
        identity = self.get(identity_id)
        if identity["shared"]:
            raise SharedReadOnlyError("A shared named voice can't be changed")
        return identity

    def list_all(self) -> list[dict]:
        owner = owner_id()
        # One snapshot: a realization added between the two reads would have no voice listed.
        with snapshot() as db:
            voices = db.execute(
                f"SELECT v.*, COUNT(p.id) AS preset_count FROM voice_identities v {_COUNTED} "
                f"WHERE {_VISIBLE} GROUP BY v.id ORDER BY v.name COLLATE NOCASE",
                (owner, owner),
            ).fetchall()
            realizations = db.execute(
                "SELECT r.* FROM voice_realizations r JOIN voice_identities v ON v.id = r.voice_identity_id "
                f"WHERE {_VISIBLE} ORDER BY r.model",
                (owner,),
            ).fetchall()
        identities = {}
        for row in voices:
            identities[row["id"]] = _identity(row, [])
        for row in realizations:
            identities[row["voice_identity_id"]]["realizations"].append(dict(row))
        return list(identities.values())

    def rename(self, identity_id: str, name: str) -> dict:
        self.own(identity_id)
        name = name.strip()
        if not name:
            raise ValueError("Voice name is required")
        try:
            with transaction() as db:
                db.execute("UPDATE voice_identities SET name = ? WHERE id = ? AND owner_id = ?",
                           (name, identity_id, owner_id()))
        except sqlite3.IntegrityError as exc:
            raise ValueError("Voice name already exists") from exc
        return self.get(identity_id)

    def update_realization(self, identity_id: str, *, model: str, voice: str,
                           reference_audio_id: str | None = None) -> dict:
        check_reference(identity_id, voice, reference_audio_id)
        with transaction() as db:
            self.own(identity_id)
            realization = self.resolve(identity_id, model)
            db.execute(
                "UPDATE voice_realizations SET voice = ?, reference_audio_id = ? WHERE id = ?",
                (voice, reference_audio_id, realization["id"]),
            )
            db.execute(
                "UPDATE profiles SET voice = ?, blend = NULL, reference_audio_id = ?, updated_at = ? "
                "WHERE voice_identity_id = ? AND COALESCE(NULLIF(model, ''), backend) = ? AND owner_id = ?",
                (voice, reference_audio_id, datetime.now(UTC).isoformat(), identity_id, model, owner_id()),
            )
        return self.resolve(identity_id, model)

    def delete_realization(self, identity_id: str, model: str) -> None:
        with transaction() as db:
            self.own(identity_id)
            realization = self.resolve(identity_id, model)
            self._detach_presets(identity_id, realization)
            db.execute("DELETE FROM voice_realizations WHERE id = ?", (realization["id"],))

    def delete(self, identity_id: str) -> None:
        """Delete the owner's own voice, or for an admin a shared one: every account's presets that use it keep its
        recipe."""
        with transaction() as db:
            identity = self.get(identity_id)
            if identity["shared"] and current_role() != "admin":
                raise SharedReadOnlyError("Only an admin can delete a shared named voice")
            # Whose presets it leaves: the owner's, or everyone's for a shared voice.
            whose, owner = ("", ()) if identity["shared"] else (" AND owner_id = ?", (owner_id(),))
            for realization in identity["realizations"]:
                self._detach_presets(identity_id, realization, whose, owner)
            db.execute(f"UPDATE profiles SET voice_identity_id = NULL WHERE voice_identity_id = ?{whose}",
                       (identity_id, *owner))
            db.execute("DELETE FROM voice_realizations WHERE voice_identity_id = ?", (identity_id,))
            db.execute("DELETE FROM voice_identities WHERE id = ?", (identity_id,))

    def references(self, reference_audio_id: str) -> bool:
        """Whether one of the owner's presets or versions uses its recording ``reference_audio_id``."""
        owner = owner_id()
        with snapshot() as db:
            return db.execute(
                "SELECT 1 FROM profiles WHERE (reference_audio_id = ? OR voice = ?) AND owner_id = ? "
                f"UNION ALL SELECT 1 FROM voice_realizations WHERE (reference_audio_id = ? OR voice = ?) "
                f"AND {_OWN_REALIZATIONS} LIMIT 1",
                (reference_audio_id, reference_audio_id, owner, reference_audio_id, reference_audio_id, owner),
            ).fetchone() is not None

    def rename_reference(self, old: str, new: str, *, named_voice: str | None = None) -> None:
        """Point the owner's presets, versions and History takes that use its recording ``old`` (as their reference
        or voice) at ``new``; takes made with ``named_voice`` (deleted) repeat with the recording instead."""
        owner = owner_id()
        with transaction() as db:
            for table, stamp, mine in (("profiles", ", updated_at = ?", "owner_id = ?"),
                                       ("voice_realizations", "", _OWN_REALIZATIONS)):
                db.execute(
                    f"UPDATE {table} SET reference_audio_id = CASE WHEN reference_audio_id = ? THEN ? "
                    f"ELSE reference_audio_id END, voice = CASE WHEN voice = ? THEN ? ELSE voice END{stamp} "
                    f"WHERE (reference_audio_id = ? OR voice = ?) AND {mine}",
                    (old, new, old, new, *((datetime.now(UTC).isoformat(),) if stamp else ()), old, old, owner),
                )
            rows = db.execute(
                "SELECT id, voice, meta_json FROM history_entries WHERE (voice = ? OR instr(meta_json, ?) > 0) "
                "AND owner_id = ?",
                (old, json.dumps(old), owner),
            ).fetchall()
            for row in rows:
                meta_json = row["meta_json"]
                try:
                    meta = json.loads(meta_json) if meta_json else None
                except ValueError:
                    meta = None
                if isinstance(meta, dict):
                    if meta.get("reference_voice") == old:
                        meta["reference_voice"] = new
                    if named_voice is not None and meta.get("named_voice") == named_voice:
                        meta.pop("named_voice")
                    meta_json = json.dumps(meta)
                db.execute(
                    "UPDATE history_entries SET voice = ?, meta_json = ? WHERE id = ?",
                    (new if row["voice"] == old else row["voice"], meta_json, row["id"]),
                )

    def _detach_presets(self, identity_id: str, realization: dict, whose: str = " AND owner_id = ?",
                        owner: tuple | None = None) -> None:
        get_db().execute(
            "UPDATE profiles SET voice_identity_id = NULL, voice = ?, blend = NULL, "
            "reference_audio_id = ?, updated_at = ? WHERE voice_identity_id = ? "
            f"AND COALESCE(NULLIF(model, ''), backend) = ?{whose}",
            (realization["voice"], realization["reference_audio_id"], datetime.now(UTC).isoformat(),
             identity_id, realization["model"], *((owner_id(),) if owner is None else owner)),
        )

    def add_realization(
        self, identity_id: str, *, model: str, voice: str, reference_audio_id: str | None = None
    ) -> dict:
        realization_id = str(uuid4())
        check_reference(identity_id, voice, reference_audio_id)
        try:
            # The check, the INSERT and the read-back in one transaction: a voice deleted in
            # between would fail the INSERT's foreign key, which reads as a duplicate model.
            with transaction() as db:
                self.own(identity_id)
                if not model.strip() or not voice.strip() or voice.strip().startswith(VOICE_PREFIX):
                    raise ValueError("A realization requires an exact model and a provider voice")
                db.execute(
                    """INSERT INTO voice_realizations
                    (id, voice_identity_id, model, voice, reference_audio_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        realization_id,
                        identity_id,
                        model.strip(),
                        voice.strip(),
                        reference_audio_id,
                        datetime.now(UTC).isoformat(),
                    ),
                )
                return self.resolve(identity_id, model.strip())
        except sqlite3.IntegrityError as exc:
            raise ValueError("This voice already has a realization for that model") from exc

    def resolve(self, identity_id: str, model: str) -> dict:
        identity = self.get(identity_id)
        for realization in identity["realizations"]:
            if realization["model"] == model:
                return {**realization, "name": identity["name"]}
        raise ValueError(f"Named voice '{identity['name']}' has no realization for {model}")


def _identity(row, realizations) -> dict:
    identity = dict(row)
    identity["shared"] = identity.pop("owner_id", None) is None
    identity["voice"] = VOICE_PREFIX + identity["id"]
    identity["realizations"] = [dict(item) for item in realizations]
    return identity


def canonical_named_voice(voice: str) -> str:
    """voice:<id> with a UUID id in its stored, lower-case form (UUID input is case-insensitive, RFC 4122)."""
    identity_id = voice[len(VOICE_PREFIX):]
    try:
        identity_id = str(UUID(identity_id))
    except ValueError:
        pass
    return VOICE_PREFIX + identity_id


def resolve_named_voice(
    model: str, voice: str, reference_audio_id: str | None = None
) -> tuple[str, str | None]:
    """Resolve only explicit named-voice IDs; provider voice strings stay unchanged."""
    if not voice.startswith(VOICE_PREFIX):
        return voice, reference_audio_id
    identity_id = canonical_named_voice(voice)[len(VOICE_PREFIX):]
    realization = VoiceIdentityManager().resolve(identity_id, model)
    saved_reference = realization["reference_audio_id"]
    if reference_audio_id and reference_audio_id != saved_reference:
        raise ValueError("Named voice reference cannot be overridden")
    return realization["voice"], saved_reference


def migrate_legacy_profiles(db: StudioConnection, profile_ids: list[str] | None = None) -> None:
    """Link legacy recipes without changing their IDs, audio, blends, or settings. Each preset's named voice is its
    owner's (a shared preset's is shared)."""
    rows = db.execute("SELECT * FROM profiles WHERE voice_identity_id IS NULL").fetchall()
    for row in rows:
        if profile_ids is not None and row["id"] not in profile_ids:
            continue
        model = row["model"] or row["backend"]
        if not model:
            continue
        owner = row["owner_id"]
        identity = db.execute(
            "SELECT id FROM voice_identities WHERE name = ? COLLATE NOCASE AND owner_id IS ?", (row["name"], owner)
        ).fetchone()
        identity_id = identity[0] if identity else str(uuid4())
        if designed_sample_owner(row["reference_audio_id"]) not in (None, identity_id):
            # Another named voice's designed sample: the preset stays standalone.
            continue
        if identity is None:
            db.execute(
                "INSERT INTO voice_identities (id, owner_id, name, created_at) VALUES (?, ?, ?, ?)",
                (identity_id, owner, row["name"], row["created_at"]),
            )
        recipe = row["blend"] or row["voice"]
        existing = db.execute(
            "SELECT voice, reference_audio_id FROM voice_realizations "
            "WHERE voice_identity_id = ? AND model = ?",
            (identity_id, model),
        ).fetchone()
        if existing is not None and tuple(existing) != (recipe, row["reference_audio_id"]):
            # A user recipe with the same label may differ. Keep it standalone.
            continue
        if existing is None:
            db.execute(
                "INSERT INTO voice_realizations (id, voice_identity_id, model, voice, reference_audio_id, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    str(uuid4()),
                    identity_id,
                    model,
                    recipe,
                    row["reference_audio_id"],
                    row["created_at"],
                ),
            )
        db.execute(
            "UPDATE profiles SET voice_identity_id = ? WHERE id = ?", (identity_id, row["id"])
        )
