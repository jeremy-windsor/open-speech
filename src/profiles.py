"""Voice profile storage manager.

A preset belongs to an account (``owner_id``; names unique per account), and each account has its own default. The
presets imported from TTS_VOICES_CONFIG (or the defaults) are shared: everyone can use one or make it their default,
nobody can change it, and an admin can delete it. Every method works for the current owner (src/auth/ownership.py):
another account's preset reads as missing.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from uuid import uuid4

from src.auth.ownership import SharedReadOnlyError, current_role, owner_id
from src.effects.chain import effect_parameter_error
from src.storage import get_db, snapshot, transaction
from src.utils.text import has_lone_surrogate
from src.voice_identities import VoiceIdentityManager, migrate_legacy_profiles

logger = logging.getLogger(__name__)


class ProfileNotFoundError(KeyError):
    """Raised when the addressed preset does not exist."""


def _is_name_conflict(error: sqlite3.IntegrityError) -> bool:
    """Whether the write failed only because another of the owner's presets already has the name."""
    return str(error) == "UNIQUE constraint failed: profiles.owner_id, profiles.name"


# The owner's presets and the shared ones, and whether each is the owner's default.
_VISIBLE = "(owner_id = ? OR owner_id IS NULL)"
_SELECT = ("SELECT profiles.*, EXISTS(SELECT 1 FROM profile_defaults d WHERE d.owner_id = ? AND d.profile_id = "
           "profiles.id) AS is_default FROM profiles")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_complete_preset(preset) -> bool:
    return isinstance(preset, dict) and all(
        isinstance(preset.get(key), str) and preset[key].strip() for key in ("name", "voice")
    )


def _as_imported(row: sqlite3.Row, preset: dict) -> bool:
    """Whether a stored preset is still exactly what import_presets made of ``preset``."""
    try:
        effects = json.loads(row["effects_json"]) if row["effects_json"] else []
    except ValueError:
        return False
    return (
        row["backend"] == preset.get("backend", "kokoro")
        and row["model"] == preset.get("model", "kokoro")
        and row["voice"] == preset["voice"]
        and row["blend"] is None
        and row["speed"] == float(preset.get("speed", 1.0))
        and row["format"] == preset.get("format", "mp3")
        and row["reference_audio_id"] == preset.get("reference_audio_id")
        and row["instructions"] == preset.get("instructions")
        and effects == preset.get("effects", [])
        and row["options_json"] in (None, "{}")
    )


def _preset_problem(preset: dict) -> str | None:
    """Why POST /api/profiles would refuse this imported preset (ProfilePayload's rules), or None."""
    speed = preset.get("speed", 1.0)
    # bool is an int subclass, and NaN fails every comparison.
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not 0.25 <= speed <= 4.0:
        return "speed must be a number from 0.25 to 4.0"
    for field in ("name", "voice", "backend", "format", "model", "instructions", "reference_audio_id"):
        if field not in preset:
            continue
        value = preset[field]
        nullable = field not in ("name", "voice", "backend", "format")   # backend and format have defaults, no null
        if not isinstance(value, str) and not (nullable and value is None):
            return f"{field} must be text"
        # YAML reads an emoji's JSON escape pair as two lone surrogates, which studio.db can't encode (ProfilePayload
        # refuses them).
        if isinstance(value, str) and has_lone_surrogate(value):
            return f"{field} has a lone surrogate (half of a UTF-16 pair, such as half an emoji), which can't be stored"
    effects = preset.get("effects", [])
    if not isinstance(effects, list) or not all(isinstance(effect, (dict, str)) for effect in effects):
        return "effects must be a list of effects"
    error = effect_parameter_error([{"type": fx} if isinstance(fx, str) else fx for fx in effects])
    if error:
        return f"effects: {error}"
    try:
        json.dumps(effects, allow_nan=False)
    except (TypeError, ValueError):
        return "effects must hold only text, finite numbers, lists and mappings"
    return None


def _row_to_profile(row: sqlite3.Row) -> dict:
    data = dict(row)
    data["is_default"] = bool(data.get("is_default"))
    data["shared"] = data.pop("owner_id", None) is None
    effects_json = data.pop("effects_json", None)
    effects = json.loads(effects_json) if effects_json else []
    data["effects"] = [{"type": effect} if isinstance(effect, str) else effect for effect in effects]
    options_json = data.pop("options_json", None)
    data["options"] = json.loads(options_json) if options_json else {}
    return data


class ProfileManager:
    def create(self, name, backend, model, voice, speed, format, blend, reference_audio_id, effects, voice_identity_id=None, instructions=None, options=None) -> dict:
        profile_id = str(uuid4())
        now = _now_iso()
        try:
            with transaction() as db:
                if voice_identity_id is not None:
                    # In the INSERT's transaction: a named voice deleted in between would fail
                    # its foreign key. Any id names a voice, so "" is an unknown one (404).
                    realization = VoiceIdentityManager().resolve(voice_identity_id, model or backend)
                    voice, blend = realization["voice"], None
                    reference_audio_id = realization["reference_audio_id"]
                db.execute(
                    """
                    INSERT INTO profiles (id, owner_id, name, backend, model, voice, speed, format, blend, reference_audio_id, effects_json, created_at, updated_at, voice_identity_id, instructions, options_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        profile_id,
                        owner_id(),
                        name,
                        backend,
                        model,
                        voice,
                        speed,
                        format,
                        blend,
                        reference_audio_id,
                        json.dumps(effects or []),
                        now,
                        now,
                        voice_identity_id,
                        instructions,
                        json.dumps(options or {}),
                    ),
                )
        except sqlite3.IntegrityError as e:
            if _is_name_conflict(e):
                raise ValueError("Profile name already exists") from e
            raise
        return self.get(profile_id) or {}

    def list_all(self) -> list[dict]:
        owner = owner_id()
        rows = get_db().execute(
            f"{_SELECT} WHERE {_VISIBLE} ORDER BY name COLLATE NOCASE ASC, owner_id IS NULL", (owner, owner)
        ).fetchall()
        return [_row_to_profile(r) for r in rows]

    def get(self, profile_id: str) -> dict | None:
        owner = owner_id()
        row = get_db().execute(f"{_SELECT} WHERE id = ? AND {_VISIBLE}", (owner, profile_id, owner)).fetchone()
        if not row:
            return None
        return _row_to_profile(row)

    def _own(self, profile_id: str) -> dict:
        """The owner's own preset: ProfileNotFoundError for none, SharedReadOnlyError for a shared one."""
        existing = self.get(profile_id)
        if not existing:
            raise ProfileNotFoundError(profile_id)
        if existing["shared"]:
            raise SharedReadOnlyError("A shared preset can't be changed")
        return existing

    def update(self, profile_id: str, **fields) -> dict:
        allowed = {"name", "backend", "model", "voice", "speed", "format", "blend", "reference_audio_id", "effects", "voice_identity_id", "instructions", "options"}
        changes = {k: v for k, v in fields.items() if k in allowed}
        try:
            # One transaction from the read to the UPDATE: a named voice deleted in between
            # would fail the UPDATE's foreign key.
            with transaction() as db:
                existing = self._own(profile_id)
                merged = {**existing, **changes}
                if "voice_identity_id" not in changes and any(
                    key in changes and changes[key] != existing.get(key)
                    for key in ("model", "voice", "blend", "reference_audio_id")
                ):
                    changes["voice_identity_id"] = None
                    merged["voice_identity_id"] = None
                if merged.get("voice_identity_id") is not None:
                    realization = VoiceIdentityManager().resolve(
                        merged["voice_identity_id"], merged.get("model") or merged["backend"]
                    )
                    changes.update(voice=realization["voice"], blend=None,
                                   reference_audio_id=realization["reference_audio_id"])
                if not changes:
                    return existing

                params = []
                sets = []
                for key, value in changes.items():
                    column = f"{key}_json" if key in ("effects", "options") else key
                    if key == "effects":
                        value = json.dumps(value or [])
                    elif key == "options":
                        value = json.dumps(value or {})
                    sets.append(f"{column} = ?")
                    params.append(value)
                sets.append("updated_at = ?")
                params.append(_now_iso())
                params.extend([profile_id, owner_id()])
                cur = db.execute(f"UPDATE profiles SET {', '.join(sets)} WHERE id = ? AND owner_id = ?", tuple(params))
        except sqlite3.IntegrityError as e:
            if _is_name_conflict(e):
                raise ValueError("Profile name already exists") from e
            raise
        if cur.rowcount == 0:
            raise ProfileNotFoundError(profile_id)
        return self.get(profile_id) or {}

    def resolve(self, profile_id: str) -> dict:
        profile = self.get(profile_id)
        if profile is None:
            raise KeyError("Preset not found")
        if profile.get("voice_identity_id"):
            realization = VoiceIdentityManager().resolve(
                profile["voice_identity_id"], profile.get("model") or profile["backend"]
            )
            profile.update(voice=realization["voice"], blend=None,
                           reference_audio_id=realization["reference_audio_id"],
                           voice_identity_name=realization["name"])
        else:
            profile["voice"] = profile.get("blend") or profile["voice"]
        return profile

    def import_presets(self, presets: list[dict]) -> None:
        """Import the YAML/default recipes once each, as shared presets."""
        imported_ids = []
        with transaction() as db:
            for preset in presets:
                if not _is_complete_preset(preset):
                    logger.warning("Skipping voice preset %r: it needs a name and a voice", preset)
                    continue
                name = preset["name"]
                # Checked before the first statement, which binds the name.
                problem = _preset_problem(preset)
                if problem:
                    # Not recorded as imported, so the entry is imported once the file is fixed.
                    logger.warning("Skipping voice preset %r: %s", name, problem)
                    continue
                if db.execute("SELECT 1 FROM shared_preset_imports WHERE name = ?", (name,)).fetchone():
                    continue
                if not db.execute(
                    "SELECT 1 FROM profiles WHERE name = ? COLLATE NOCASE AND owner_id IS NULL", (name,)
                ).fetchone():
                    profile_id = str(uuid4())
                    now = _now_iso()
                    db.execute(
                        """INSERT INTO profiles
                        (id, name, backend, model, voice, speed, format, reference_audio_id,
                         effects_json, instructions, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (profile_id, name, preset.get("backend", "kokoro"),
                         preset.get("model", "kokoro"), preset["voice"],
                         float(preset.get("speed", 1.0)), preset.get("format", "mp3"),
                         preset.get("reference_audio_id"), json.dumps(preset.get("effects", [])),
                         preset.get("instructions"), now, now),
                    )
                    imported_ids.append(profile_id)
                db.execute("INSERT INTO shared_preset_imports VALUES (?)", (name,))
            migrate_legacy_profiles(db, imported_ids)

    def shared_recordings(self) -> set[str]:
        """The recordings the shared presets and named voices name."""
        with snapshot() as db:
            rows = db.execute(
                "SELECT reference_audio_id FROM profiles WHERE owner_id IS NULL AND reference_audio_id IS NOT NULL "
                "UNION SELECT r.reference_audio_id FROM voice_realizations r JOIN voice_identities i ON "
                "i.id = r.voice_identity_id WHERE i.owner_id IS NULL AND r.reference_audio_id IS NOT NULL"
            ).fetchall()
        return {row[0] for row in rows if row[0]}

    def shared_recording_users(self) -> dict[str, list[dict]]:
        """For each recording a shared preset or named voice names: those presets and voices, by name ({kind:
        "preset" or "voice", id, name})."""
        with snapshot() as db:
            rows = db.execute(
                "SELECT reference_audio_id AS ref, 'preset' AS kind, id, name FROM profiles WHERE owner_id IS NULL "
                "AND reference_audio_id IS NOT NULL UNION SELECT r.reference_audio_id, 'voice', i.id, i.name FROM "
                "voice_realizations r JOIN voice_identities i ON i.id = r.voice_identity_id WHERE i.owner_id IS NULL "
                "AND r.reference_audio_id IS NOT NULL ORDER BY 2, 4 COLLATE NOCASE"
            ).fetchall()
        users: dict[str, list[dict]] = {}
        for row in rows:
            if row["ref"]:
                users.setdefault(row["ref"], []).append({"kind": row["kind"], "id": row["id"], "name": row["name"]})
        return users

    def share_unchanged_imports(self, presets: list[dict]) -> int:
        """At the first start with accounts: a preset imported before them (``preset_imports``) that is still exactly
        what the import made becomes the shared one, with its named voice when that voice holds nothing else. One that
        was changed stays its owner's, and the original is imported again as the shared one; one that was deleted or
        renamed is not imported again. Returns how many became shared."""
        from src.auth.ownership import LEGACY_OWNER

        shared = 0
        with transaction() as db:
            imported = {row["name"].casefold() for row in db.execute("SELECT name FROM preset_imports")}
            for preset in presets:
                if not _is_complete_preset(preset) or preset["name"].casefold() not in imported:
                    continue
                if db.execute("SELECT 1 FROM shared_preset_imports WHERE name = ?", (preset["name"],)).fetchone():
                    continue
                row = db.execute(
                    "SELECT * FROM profiles WHERE name = ? COLLATE NOCASE AND owner_id = ?", (preset["name"], LEGACY_OWNER)
                ).fetchone()
                if row is None:
                    db.execute("INSERT INTO shared_preset_imports VALUES (?)", (preset["name"],))
                    continue
                if not _as_imported(row, preset):
                    continue
                db.execute("UPDATE profiles SET owner_id = NULL WHERE id = ?", (row["id"],))
                identity_id = row["voice_identity_id"]
                if identity_id is not None:
                    others = db.execute(
                        "SELECT COUNT(*) FROM profiles WHERE voice_identity_id = ? AND id != ?", (identity_id, row["id"])
                    ).fetchone()[0]
                    versions = db.execute(
                        "SELECT COUNT(*) FROM voice_realizations WHERE voice_identity_id = ?", (identity_id,)
                    ).fetchone()[0]
                    if others == 0 and versions == 1:
                        db.execute("UPDATE voice_identities SET owner_id = NULL WHERE id = ?", (identity_id,))
                    else:  # the voice is its owner's: the shared preset speaks its own recipe
                        db.execute("UPDATE profiles SET voice_identity_id = NULL WHERE id = ?", (row["id"],))
                db.execute("INSERT INTO shared_preset_imports VALUES (?)", (preset["name"],))
                shared += 1
        return shared

    def remove_owner(self, owner: int) -> int:
        """Delete every preset and named voice of ``owner`` (its account was deleted), and its default. Returns how
        many presets and named voices there were."""
        with transaction() as db:
            db.execute("DELETE FROM profile_defaults WHERE owner_id = ?", (owner,))
            removed = db.execute("DELETE FROM profiles WHERE owner_id = ?", (owner,)).rowcount
            db.execute("DELETE FROM voice_realizations WHERE voice_identity_id IN "
                       "(SELECT id FROM voice_identities WHERE owner_id = ?)", (owner,))
            removed += db.execute("DELETE FROM voice_identities WHERE owner_id = ?", (owner,)).rowcount
        return removed

    def delete(self, profile_id: str) -> bool:
        """Delete the owner's own preset, or for an admin a shared one, which then is nobody's default."""
        existing = self.get(profile_id)
        if not existing:
            return False
        if existing["shared"] and current_role() != "admin":
            raise SharedReadOnlyError("Only an admin can delete a shared preset")
        with transaction() as db:
            if existing["shared"]:
                cur = db.execute("DELETE FROM profiles WHERE id = ? AND owner_id IS NULL", (profile_id,))
            else:
                cur = db.execute("DELETE FROM profiles WHERE id = ? AND owner_id = ?", (profile_id, owner_id()))
        return cur.rowcount > 0

    def set_default(self, profile_id: str) -> None:
        """Make a preset (the owner's own, or a shared one) the owner's default."""
        with transaction() as db:
            if self.get(profile_id) is None:
                raise KeyError(profile_id)
            db.execute("INSERT OR REPLACE INTO profile_defaults (owner_id, profile_id) VALUES (?, ?)",
                       (owner_id(), profile_id))

    def get_default(self) -> dict | None:
        owner = owner_id()
        with snapshot() as db:
            row = db.execute(
                f"{_SELECT} WHERE id = (SELECT profile_id FROM profile_defaults WHERE owner_id = ?) AND {_VISIBLE}",
                (owner, owner, owner),
            ).fetchone()
        if not row:
            return None
        return _row_to_profile(row)
