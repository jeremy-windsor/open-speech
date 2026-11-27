"""Persistent voice reference library for cloning.

Each account has its own folder, ``<OS_VOICE_LIBRARY_PATH>/users/<user id>``: names are unique per account, the
count limit (OS_VOICE_LIBRARY_MAX_COUNT) is per account, and every method works in the current owner's folder
(src/auth/ownership.py), so another account's recording reads as missing. Recordings saved before accounts, in the
library's own folder, move to the first admin's at startup (claim_legacy).

``<OS_VOICE_LIBRARY_PATH>/shared`` holds the recordings that shared presets and named voices name. Only recordings
saved before accounts go there, once, at the first start with accounts (share_legacy); a recording an account saves
is never shared. Every account reads them, read-only: a name the account has no recording of reads the shared one.
Admins list and delete them (list_shared, delete_shared).
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import threading
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from src.auth.ownership import owner_id

logger = logging.getLogger(__name__)
MAX_TRANSCRIPT_CHARS = 10_000


class VoiceNotFoundError(KeyError):
    """Raised when a named voice entry does not exist."""


class VoiceNameTakenError(ValueError):
    """Another voice is saved under the file name this name stores as."""


class DesignedSampleError(ValueError):
    """Raised when a library write would change a designed voice's sample, which only its named voice changes."""


DESIGNED_PREFIX = "designed_"
SHARED_FOLDER = "shared"


def designed_sample_name(identity_id: str) -> str:
    """The library name of a designed named voice's sample."""
    return DESIGNED_PREFIX + identity_id.lower().replace("-", "_")


_DESIGNED_NAME = re.compile(r"designed_([0-9a-f]{8})_([0-9a-f]{4})_([0-9a-f]{4})_([0-9a-f]{4})_([0-9a-f]{12})")


def designed_sample_owner(name: str | None) -> str | None:
    """The named voice (its id) whose designed sample ``name`` is, by the name designed_sample_name gives."""
    if not name:
        return None
    match = _DESIGNED_NAME.fullmatch(name.strip().lower().replace("-", "_"))
    return "-".join(match.groups()) if match else None


@dataclass(frozen=True)
class WavInfo:
    frames: int
    sample_rate: int
    channels: int
    sample_width: int

    @property
    def duration_seconds(self) -> float:
        return self.frames / self.sample_rate


def _wav_info(data: bytes) -> WavInfo | None:
    """Inspect a complete PCM WAV containing at least one audio frame."""
    try:
        with wave.open(io.BytesIO(data), "rb") as wav_file:
            frame_size = wav_file.getnchannels() * wav_file.getsampwidth()
            remaining_frames = wav_file.getnframes()
            if frame_size <= 0 or remaining_frames <= 0 or wav_file.getframerate() <= 0:
                return None

            info = WavInfo(
                frames=remaining_frames,
                sample_rate=wav_file.getframerate(),
                channels=wav_file.getnchannels(),
                sample_width=wav_file.getsampwidth(),
            )

            while remaining_frames > 0:
                requested_frames = min(remaining_frames, 8192)
                frame_bytes = wav_file.readframes(requested_frames)
                if len(frame_bytes) != requested_frames * frame_size:
                    return None
                remaining_frames -= requested_frames
    except (EOFError, OSError, wave.Error):
        return None
    return info


def _file_facts(path: Path) -> dict:
    """An audio file's size, and its length from the WAV header: the file isn't read."""
    facts: dict = {}
    try:
        facts["size_bytes"] = path.stat().st_size
        with wave.open(str(path), "rb") as wav_file:
            if wav_file.getframerate() > 0:
                facts["duration_s"] = round(wav_file.getnframes() / wav_file.getframerate(), 2)
    except (EOFError, OSError, wave.Error):
        pass
    return facts


class VoiceLibraryManager:
    def __init__(
        self,
        library_path: str | Path,
        max_count: int = 0,
        max_seconds: int = 60,
    ) -> None:
        self.library_path = Path(library_path)
        self.max_count = max_count  # 0 = unlimited
        self.max_seconds = max_seconds  # 0 = unlimited
        self._lock = threading.RLock()
        with self._lock:
            try:
                self.library_path.mkdir(parents=True, exist_ok=True)
            except PermissionError as exc:
                raise PermissionError(
                    f"Can't create the voice library folder {self.library_path} (OS_VOICE_LIBRARY_PATH): {exc.strerror}. "
                    "Running from source? Put local data paths in .env and start with `uv run --env-file .env` "
                    "(docs/DEVELOPMENT.md)."
                ) from exc

    def _folder(self, owner: int | None = None) -> Path:
        """The owner's folder (the current owner's without ``owner``)."""
        return self.library_path / "users" / str(owner_id() if owner is None else owner)

    def _shared_folder(self) -> Path:
        return self.library_path / SHARED_FOLDER

    def _readable(self, name: str) -> tuple[dict, Path]:
        """The metadata and audio file of the owner's entry ``name``, else of the shared one (its metadata says
        ``shared``); VoiceNotFoundError for neither."""
        safe_name = self._lookup_name(name)
        with self._lock:
            for folder in (self._folder(), self._shared_folder()):
                try:
                    metadata = self._read_metadata(folder / f"{safe_name}.meta.json", name)
                except VoiceNotFoundError:
                    continue
                ext = self._extension_for_content_type(metadata.get("content_type", "audio/wav"))
                path = folder / f"{safe_name}.audio.{ext}"
                if path.is_file():
                    return ({**metadata, "shared": True} if folder == self._shared_folder() else metadata), path
            raise VoiceNotFoundError(name)

    def audio_path(self, name: str) -> Path:
        """The audio file of the owner's entry ``name`` (or the shared one); VoiceNotFoundError for none."""
        return self._readable(name)[1]

    def share_legacy(self, names) -> list[str]:
        """Copy the recordings saved before accounts (in the library's own folder) that are named ``names`` into the
        shared folder, each one it doesn't have yet. Runs before claim_legacy moves them. Returns the names copied."""
        import shutil

        copied = []
        with self._lock:
            target = self._shared_folder()
            for name in sorted({name for name in names if isinstance(name, str)}):
                try:
                    safe_name = self._sanitize_name(name)
                except ValueError:
                    continue
                meta_path = self.library_path / f"{safe_name}.meta.json"
                if (target / meta_path.name).exists() or not meta_path.is_file():
                    continue
                target.mkdir(parents=True, exist_ok=True)
                for path in [*self.library_path.glob(f"{safe_name}.audio.*"), meta_path]:   # the metadata last
                    shutil.copy2(path, target / path.name)
                copied.append(safe_name)
        return copied

    def list_shared(self) -> list[dict]:
        """The shared recordings' metadata, by name, with their size and length also when the metadata lacks them."""
        with self._lock:
            folder = self._shared_folder()
            shared = []
            for meta_path in sorted(folder.glob("*.meta.json")) if folder.is_dir() else []:
                try:
                    metadata = self._read_metadata(meta_path, meta_path.name)
                except VoiceNotFoundError:
                    continue
                name = meta_path.name[: -len(".meta.json")]
                audio = next(iter(sorted(folder.glob(f"{name}.audio.*"))), None)
                if audio is not None and ("size_bytes" not in metadata or "duration_s" not in metadata):
                    metadata = {**_file_facts(audio), **metadata}
                shared.append({**metadata, "shared": True})
            return shared

    def entry_name(self, name: str) -> str:
        """The name the entry called ``name`` is listed under; VoiceNotFoundError when none can be."""
        return self._lookup_name(name)

    def delete_shared(self, name: str) -> None:
        """Delete a shared recording (an account's own of the same name stays); VoiceNotFoundError for none."""
        safe_name = self._lookup_name(name)
        with self._lock:
            folder = self._shared_folder()
            files = [folder / f"{safe_name}.meta.json", *folder.glob(f"{safe_name}.audio.*")]
            if not any(path.exists() for path in files):
                raise VoiceNotFoundError(name)
            for path in files:
                path.unlink(missing_ok=True)

    def claim_legacy(self, owner: int) -> int:
        """The recordings saved before accounts, in the library's own folder, move to ``owner``'s folder. An entry
        whose name ``owner`` already has stays where it is, with a warning. Returns how many moved."""
        moved = 0
        with self._lock:
            target = self._folder(owner)
            for meta_path in sorted(self.library_path.glob("*.meta.json")):
                safe_name = meta_path.name.removesuffix(".meta.json")
                files = [meta_path, *self.library_path.glob(f"{safe_name}.audio.*")]
                if any((target / path.name).exists() for path in files):
                    logger.warning("Voice library: %s is already in the first admin's folder; left in place", safe_name)
                    continue
                target.mkdir(parents=True, exist_ok=True)
                for path in sorted(files, key=lambda item: item == meta_path):   # the metadata last
                    path.replace(target / path.name)
                moved += 1
        return moved

    def remove_owner(self, owner: int) -> int:
        """Delete every entry of ``owner`` (its account was deleted). Returns how many there were."""
        import shutil

        with self._lock:
            folder = self._folder(owner)
            count = len(list(folder.glob("*.meta.json"))) if folder.is_dir() else 0
            shutil.rmtree(folder, ignore_errors=True)
        return count

    def save(
        self,
        name: str,
        audio_bytes: bytes,
        content_type: str = "audio/wav",
        transcript: str | None = None,
        *,
        designed: dict | None = None,
        max_seconds: float | None = None,
    ) -> dict:
        """Store validated PCM WAV bytes; the supplied media type is discarded.

        ``designed`` marks a designed voice's sample (its metadata's ``designed`` block): it is left out of
        list_voices(), and only a save with ``designed`` replaces it. ``max_seconds`` is a stricter limit than the
        library's own.
        """
        safe_name = self._sanitize_name(name)
        if not audio_bytes:
            raise ValueError("Audio data is empty")
        wav_info = _wav_info(audio_bytes)
        if wav_info is None:
            raise ValueError(
                "Reference audio must be valid WAV format with at least one complete audio frame. "
                "Convert MP3/OGG/FLAC to WAV before uploading."
            )
        limits = [limit for limit in (self.max_seconds, max_seconds) if limit is not None and limit > 0]
        if limits and wav_info.duration_seconds > min(limits):
            raise ValueError(
                "Reference audio is too long "
                f"({wav_info.duration_seconds:.2f}s). Max: {min(limits):g}s"
            )
        # The library accepts only validated PCM WAV bytes. Never persist a
        # caller-supplied media type because the preview route serves this
        # content inline on the application origin.
        content_type = "audio/wav"
        ext = self._extension_for_content_type(content_type)
        created_at = datetime.now(timezone.utc).isoformat()
        normalized_transcript = self._normalize_transcript(transcript)
        metadata = {
            "name": safe_name,
            # As it was typed: two names that store in one file name ("Zoë", "Zo") don't replace each other.
            "label": name.strip(),
            "size_bytes": len(audio_bytes),
            "content_type": content_type,
            "sha256": hashlib.sha256(audio_bytes).hexdigest(),
            "created_at": created_at,
            "duration_s": round(wav_info.duration_seconds, 2),
            "sample_rate": wav_info.sample_rate,
            "channels": wav_info.channels,
        }
        if normalized_transcript:
            metadata["transcript"] = normalized_transcript
        if designed is not None:
            metadata["designed"] = dict(designed)

        meta_path = self._meta_path(safe_name)
        audio_path = self._folder() / f"{safe_name}.audio.{ext}"

        with self._lock:
            self._folder().mkdir(parents=True, exist_ok=True)
            if designed is None and self._designed(meta_path):
                raise DesignedSampleError(f"'{safe_name}' is a designed voice's sample")
            clash = self._label_clash(meta_path, name.strip(), safe_name)
            if clash is not None:
                raise VoiceNameTakenError(
                    f"'{name.strip()}' would replace the voice '{clash}', saved under the same name ({safe_name}): "
                    "choose another name"
                )
            if designed is None and not meta_path.exists():
                self._check_room()

            transaction_id = uuid4().hex
            staged_audio_path = self._folder() / f".{safe_name}.{transaction_id}.audio.tmp"
            staged_meta_path = self._folder() / f".{safe_name}.{transaction_id}.meta.tmp"
            backup_audio_path = self._folder() / f".{safe_name}.{transaction_id}.audio.backup"
            audio_backed_up = False
            audio_installed = False
            committed = False
            try:
                staged_audio_path.write_bytes(audio_bytes)
                staged_meta_path.write_text(json.dumps(metadata), encoding="utf-8")

                if audio_path.exists():
                    audio_path.replace(backup_audio_path)
                    audio_backed_up = True
                staged_audio_path.replace(audio_path)
                audio_installed = True
                staged_meta_path.replace(meta_path)
                committed = True
            except Exception:
                if audio_installed:
                    audio_path.unlink(missing_ok=True)
                if audio_backed_up:
                    backup_audio_path.replace(audio_path)
                raise
            finally:
                cleanup_paths = [staged_audio_path, staged_meta_path]
                if committed:
                    cleanup_paths.append(backup_audio_path)
                for cleanup_path in cleanup_paths:
                    try:
                        cleanup_path.unlink(missing_ok=True)
                    except OSError:
                        logger.warning("Could not remove voice-library staging file %s", cleanup_path)

            # Metadata now points at the committed WAV. Remove any obsolete
            # legacy extension only after the new pair is safely installed.
            for existing in self._folder().glob(f"{safe_name}.audio.*"):
                if existing != audio_path:
                    try:
                        existing.unlink(missing_ok=True)
                    except OSError:
                        logger.warning("Could not remove obsolete voice audio %s", existing)

        return metadata

    def list_voices(self) -> list[dict]:
        """The owner's recordings: every entry but designed voices' samples."""
        with self._lock:
            voices: list[dict] = []
            if not self._folder().is_dir():
                return voices
            for meta_path in self._folder().glob("*.meta.json"):
                try:
                    item = json.loads(meta_path.read_text(encoding="utf-8"))
                    if not isinstance(item, dict) or "designed" in item:
                        continue
                    # Skip entries whose audio file is missing (corrupted state)
                    ct = item.get("content_type", "audio/wav")
                    ext = self._extension_for_content_type(ct)
                    safe_name = item.get("name", "")
                    audio_path = self._folder() / f"{safe_name}.audio.{ext}"
                    if not audio_path.exists():
                        logger.warning("Voice library: audio file missing for '%s' — skipping", safe_name)
                        continue
                    voices.append(item)
                except Exception as exc:
                    logger.warning("Voice library: skipping corrupted metadata %s (%s)", meta_path, exc)
                    continue
            voices.sort(key=lambda x: x.get("name", ""))
            return voices

    def get(self, name: str) -> tuple[bytes, dict]:
        """The owner's entry ``name`` (or the shared one): its audio and metadata."""
        with self._lock:
            metadata, audio_path = self._readable(name)
            return audio_path.read_bytes(), metadata

    def metadata(self, name: str) -> dict:
        """What get() returns besides the audio, without reading the audio file."""
        return self._readable(name)[0]

    def delete(self, name: str, *, designed: bool = False) -> None:
        """Delete an entry; a designed voice's sample only with ``designed``."""
        safe_name = self._lookup_name(name)
        with self._lock:
            meta_path = self._meta_path(safe_name)
            matched_audio = list(self._folder().glob(f"{safe_name}.audio.*"))
            if not meta_path.exists() and not matched_audio:
                raise VoiceNotFoundError(name)
            if not designed and self._designed(meta_path):
                raise DesignedSampleError(f"'{safe_name}' is a designed voice's sample")

            meta_path.unlink(missing_ok=True)
            for p in matched_audio:
                p.unlink(missing_ok=True)

    def set_transcript(self, name: str, transcript: str | None) -> dict:
        """Update only a saved reference transcript and return its metadata."""
        safe_name = self._lookup_name(name)
        with self._lock:
            meta_path = self._meta_path(safe_name)
            metadata = self._read_metadata(meta_path, name)
            if "designed" in metadata:
                raise DesignedSampleError(f"'{safe_name}' is a designed voice's sample")
            normalized_transcript = self._normalize_transcript(transcript)
            if normalized_transcript:
                metadata["transcript"] = normalized_transcript
            else:
                metadata.pop("transcript", None)
            meta_path.write_text(json.dumps(metadata), encoding="utf-8")
            return metadata

    def free_name(self, name: str) -> str:
        """A name no entry has, from ``name`` by the safe-name rules: name, name_2, name_3, ..."""
        try:
            base = self._sanitize_name(name)
        except ValueError:
            base = "voice"
        with self._lock:
            for n in range(1, 10_000):
                suffix = "" if n == 1 else f"_{n}"
                candidate = base[: 64 - len(suffix)] + suffix
                if not self._taken(candidate):
                    return candidate
        raise ValueError("No free voice name")

    def move(self, name: str, new_name: str, *, designed: dict | None) -> dict:
        """Rename an entry to ``new_name`` (which must be free), with ``designed`` as its designed block; None makes
        it an ordinary recording."""
        safe_name = self._lookup_name(name)
        new_safe = self._sanitize_name(new_name)
        with self._lock:
            meta_path = self._meta_path(safe_name)
            if not meta_path.exists():
                raise VoiceNotFoundError(name)
            if self._taken(new_safe):
                raise ValueError(f"Voice '{new_safe}' already exists")
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            if designed is None and "designed" in metadata:
                self._check_room()
            ext = self._extension_for_content_type(metadata.get("content_type", "audio/wav"))
            audio_path = self._folder() / f"{safe_name}.audio.{ext}"
            if not audio_path.exists():
                raise VoiceNotFoundError(name)
            metadata["name"] = new_safe
            metadata.pop("designed", None)
            if designed is not None:
                metadata["designed"] = dict(designed)
            new_audio = self._folder() / f"{new_safe}.audio.{ext}"
            new_meta = self._meta_path(new_safe)
            staged_meta = self._folder() / f".{new_safe}.{uuid4().hex}.meta.tmp"
            audio_path.replace(new_audio)
            try:
                staged_meta.write_text(json.dumps(metadata), encoding="utf-8")
                staged_meta.replace(new_meta)
            except Exception:
                new_audio.replace(audio_path)
                staged_meta.unlink(missing_ok=True)
                raise
            meta_path.unlink(missing_ok=True)
            return metadata

    def _check_room(self) -> None:
        """Room for one more recording (max_count 0 = unlimited); designed voices' samples don't count."""
        if self.max_count <= 0:
            return
        if sum(1 for path in self._folder().glob("*.meta.json") if not self._designed(path)) >= self.max_count:
            raise ValueError(
                f"Voice library is full ({self.max_count} voices max). Delete a voice before adding more."
            )

    def _taken(self, safe_name: str) -> bool:
        return self._meta_path(safe_name).exists() or any(self._folder().glob(f"{safe_name}.audio.*"))

    @staticmethod
    def _read_metadata(meta_path: Path, name: str) -> dict:
        """A voice's metadata; VoiceNotFoundError when there is none or it is damaged (listing skips it too)."""
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise VoiceNotFoundError(name) from None
        except (OSError, ValueError) as exc:
            logger.warning("Voice library: metadata %s is damaged (%s); the voice reads as missing", meta_path, exc)
            raise VoiceNotFoundError(name) from None
        if not isinstance(metadata, dict):
            logger.warning("Voice library: metadata %s is damaged; the voice reads as missing", meta_path)
            raise VoiceNotFoundError(name)
        return metadata

    def _label_clash(self, meta_path: Path, label: str, safe_name: str) -> str | None:
        """The name another voice was saved under that is stored in the same file name, or None. The file name itself
        (what the list shows as ``name``) always names that voice."""
        if label.casefold() == safe_name:
            return None
        try:
            saved = json.loads(meta_path.read_text(encoding="utf-8")).get("label")
        except (OSError, ValueError, AttributeError):
            return None
        return saved if isinstance(saved, str) and saved.casefold() != label.casefold() else None

    def _designed(self, meta_path: Path) -> bool:
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return isinstance(metadata, dict) and "designed" in metadata

    def exists(self, name: str) -> bool:
        try:
            safe_name = self._lookup_name(name)
        except VoiceNotFoundError:
            return False
        with self._lock:
            return self._meta_path(safe_name).exists()

    def _meta_path(self, safe_name: str) -> Path:
        return self._folder() / f"{safe_name}.meta.json"

    def _normalize_transcript(self, transcript: str | None) -> str | None:
        if not transcript or not transcript.strip():
            return None
        normalized = transcript.strip()
        if len(normalized) > MAX_TRANSCRIPT_CHARS:
            raise ValueError(
                f"Reference transcript is too long. Max: {MAX_TRANSCRIPT_CHARS} characters"
            )
        return normalized

    def _lookup_name(self, name: str) -> str:
        # save() rejects a name with no usable characters, so no entry can exist under it.
        try:
            return self._sanitize_name(name)
        except ValueError:
            raise VoiceNotFoundError(name) from None

    def _sanitize_name(self, name: str) -> str:
        safe = name.strip().lower()
        safe = safe.replace(" ", "_").replace("-", "_")
        safe = re.sub(r"[^a-z0-9_]", "", safe)
        safe = safe[:64]
        if not safe:
            raise ValueError("Voice name must contain at least one alphanumeric character")
        return safe

    def _extension_for_content_type(self, content_type: str) -> str:
        ct = content_type.lower().strip()
        mapping = {
            "audio/wav": "wav",
            "audio/x-wav": "wav",
            "audio/mp3": "mp3",
            "audio/mpeg": "mp3",
            "audio/ogg": "ogg",
            "audio/flac": "flac",
        }
        return mapping.get(ct, "wav")
