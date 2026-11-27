"""Every account's data is its own (src/auth/ownership.py).

The walker below goes over every route the app registers that takes an id in its path, HTTP and WebSocket: each is
either one whose id names an account's own item (user B gets 404 for user A's, and A's item stays as it was), or is
listed in NOT_OWNED with the reason its id isn't an account's item. A new route with an id that is in neither fails
the walker, so it can't be left unfiltered. Ids sent in a body or a query (Composer sources, Ask AI's input, a named
voice or a recording in speech, Live Reader and realtime) have their own tests further down, as do uniqueness per
account, the migration of data from before accounts, History pruning per account, signed Reader links, the shared
slots, deleting an account and what it left behind, the speech cache, the batch queue and book-job turns per account,
and shared presets' recordings. The AI assistants are the admins' to define and every account's to pick: a second
walker sends every route a member may call addresses and checks the server contacts none. The last test checks that
no setting, variable or header turns signing in or the separation off.
"""

from __future__ import annotations

import io
import json
import re
import sqlite3
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from argon2 import PasswordHasher
from fastapi.testclient import TestClient
from starlette.routing import Mount, WebSocketRoute

from src import storage
from src.auth import core as accounts
from src.auth import ownership, passwords
from src.auth import store as auth_store
from src.auth.ownership import LEGACY_OWNER, acting_as
from src.batch.store import BatchJob
from src.conversation import ConversationManager
from src.history import HistoryManager
from src.profiles import ProfileManager
from src.reader.sources import parse_pasted
from src.voice_identities import VoiceIdentityManager

pytestmark = pytest.mark.real_auth

ORIGIN = {"origin": "https://testserver"}
SECRET = "Alice's private words"


def _wav(seconds: float = 0.3, rate: int = 24000) -> bytes:
    samples = (0.2 * np.sin(2 * np.pi * 440 * np.arange(int(rate * seconds)) / rate) * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())
    return buffer.getvalue()


@pytest.fixture
def world(monkeypatch, tmp_path):
    """Two members, Alice and Bob, each with an API token, and the app (no lifespan) on data of its own."""
    import src.main as main_module
    from src.config import settings

    for name, value in {
        "os_auth_db_path": str(tmp_path / "auth.db"), "os_studio_db_path": str(tmp_path / "studio.db"),
        "os_conversations_dir": str(tmp_path / "conversations"), "os_composer_dir": str(tmp_path / "composer"),
        "reader_cache_dir": str(tmp_path / "reader"), "os_trust_proxy": False, "os_cors_origins": "",
        "os_ws_allowed_origins": "", "os_allowed_hosts": "", "os_rate_limit": 0,
        "tts_enabled": True, "os_assistant_url": "http://ai-server.local:8000/v1",
        "os_assistant_connection_locked": False,
    }.items():
        monkeypatch.setattr(settings, name, value)
    monkeypatch.setattr(passwords, "_hasher", PasswordHasher(time_cost=1, memory_cost=8, parallelism=1))
    passwords.dummy_hash.cache_clear()
    old = (storage._conn, storage._shared, storage._opened, storage._reader, storage._reader_for)
    storage._conn = storage._shared = storage._opened = storage._reader = storage._reader_for = None
    storage.init_db()
    from src.reader import store as reader_store_module
    reader_store_module.close()
    library = main_module.VoiceLibraryManager(tmp_path / "voices")
    monkeypatch.setattr(main_module, "voice_library", library)
    monkeypatch.setattr(main_module.composer_manager, "voice_library", library)
    monkeypatch.setattr(main_module.composer_manager, "output_dir", tmp_path / "composer")
    (tmp_path / "composer").mkdir()
    batch = main_module.BatchJobStore(tmp_path / "batch_jobs.db")
    monkeypatch.setattr(main_module, "batch_store", batch)
    monkeypatch.setattr(main_module.reader_renderer, "cache_dir", tmp_path / "reader")
    app = main_module.create_app()
    store = accounts.store_for(settings)
    from src import assistant

    assistant.set_client(None)   # as startup does: each account's client is built on its first use

    def member(name: str, role: str = "member"):
        user = store.create_user(name, passwords.hash_password("a long password"), role, now=time.time())
        token = accounts.new_token()
        store.create_token(user_id=user["id"], name="test", token_hash=accounts.token_hash(token),
                           prefix=token[:accounts.TOKEN_SHOWN_CHARS], now=time.time(), expires_at=None)
        client = TestClient(app, base_url="https://testserver",
                            headers={**ORIGIN, "Authorization": f"Bearer {token}"})
        return SimpleNamespace(id=user["id"], name=name, client=client, token=token)

    alice, bob = member("alice"), member("bob")
    yield SimpleNamespace(app=app, main=main_module, settings=settings, alice=alice, bob=bob, library=library,
                          batch=batch, store=store, member=member, tmp_path=tmp_path)
    import asyncio

    asyncio.run(assistant.close_client())
    batch._conn.close() if batch._conn is not None else None
    storage.close()
    reader_store_module.close()
    storage._conn, storage._shared, storage._opened, storage._reader, storage._reader_for = old
    auth_store.close_all()
    passwords.dummy_hash.cache_clear()


def alices_items(w) -> SimpleNamespace:
    """One of everything, saved by Alice through the stores (as her requests would)."""
    main = w.main
    with acting_as(w.alice.id):
        w.library.save("alice_voice", _wav(), transcript=SECRET)
        named = VoiceIdentityManager().create("Alice's voice")
        VoiceIdentityManager().add_realization(named["id"], model="kokoro", voice="af_heart")
        preset = ProfileManager().create(name="Alice's preset", backend="kokoro", model="kokoro", voice="af_heart",
                                         speed=1.0, format="mp3", blend=None, reference_audio_id=None, effects=[])
        entry = HistoryManager().log_stt("whisper", "alice.wav", SECRET)
        conversation = ConversationManager().create("Alice's script", [{"speaker": "A", "text": SECRET}])
        render = w.tmp_path / "conversations" / conversation["id"] / "render.wav"
        render.parent.mkdir(parents=True)
        render.write_bytes(_wav())
        with storage.transaction() as db:
            db.execute("UPDATE conversations SET render_output_path = ? WHERE id = ?", (str(render), conversation["id"]))
        mix_file = w.tmp_path / "composer" / "render_alice.wav"
        mix_file.write_bytes(_wav())
        main.composer_manager._save_composition(composition_id="mix-alice", name="Alice's mix", sample_rate=24000,
                                                output_path=str(mix_file), tracks=[], meta={})
        document_id, _ = main.reader_store.save_document(parse_pasted(f"# Chapter\n\n{SECRET}", title="Alice's book"))
        job_id = "a" * 32
        from src.assistant import presets as assistant_presets
        from src.reader.store import _writing
        book = json.dumps(assistant_presets.effective("book", None, purpose="book").to_dict())
        with _writing() as db:
            db.execute(
                "INSERT INTO assistant_jobs (id, owner_id, document_id, preset_id, settings_json, title, status, "
                "created, updated) VALUES (?, ?, ?, 'book', ?, 'Alice''s job', 'done', '2026', '2026')",
                (job_id, w.alice.id, document_id, book))
        w.batch.create(BatchJob(job_id="batch-alice", status="done", created_at=time.time(), model="whisper",
                                files=["alice.wav"], results=[{"text": SECRET}]))
    session_id = w.store.list_sessions(w.alice.id)[0]["public_id"] if w.store.list_sessions(w.alice.id) else "none"
    token_id = w.store.list_tokens(w.alice.id)[0]["id"]
    passkey = w.store.add_passkey(user_id=w.alice.id, credential_id="alice-key", public_key=b"key", sign_count=0,
                                  rp_id="speech.example.com", name="Alice's key", transports="", now=time.time(),
                                  cap=20)
    w.store.remember_device(user_id=w.alice.id, id_hash="a" * 64, replaces=None, now=time.time(), user_agent="Alice's",
                            cap=20)
    device = w.store.find_device(w.alice.id, "a" * 64)
    return SimpleNamespace(recording="alice_voice", named=named["id"], preset=preset["id"], entry=entry,
                           conversation=conversation["id"], turn=conversation["turns"][0]["id"], mix="mix-alice",
                           document=document_id, job=job_id, batch="batch-alice", session=session_id,
                           token=str(token_id), passkey=str(passkey["id"]), device=str(device["id"]))


# What each id-taking route is asked with: its path's values from Alice's items, and a body that passes validation,
# so the answer is about whose the item is. None for the body: none.
def _form():
    return {"data": {"model": "kokoro", "description": "warm", "transcript": "hello"},
            "files": {"audio": ("s.wav", _wav(), "audio/wav")}}


OWNED = {
    ("GET", "/api/voices/library/{name}"): lambda i: ({"name": i.recording}, None),
    ("GET", "/api/voices/library/{name}/audio"): lambda i: ({"name": i.recording}, None),
    ("PATCH", "/api/voices/library/{name}"): lambda i: ({"name": i.recording}, {"json": {"transcript": "Bob's"}}),
    ("DELETE", "/api/voices/library/{name}"): lambda i: ({"name": i.recording}, None),
    ("PATCH", "/api/voices/identities/{identity_id}"): lambda i: ({"identity_id": i.named}, {"json": {"name": "Bob's"}}),
    ("DELETE", "/api/voices/identities/{identity_id}"): lambda i: ({"identity_id": i.named}, None),
    ("PUT", "/api/voices/designed/{identity_id}"): lambda i: ({"identity_id": i.named}, _form()),
    ("POST", "/api/voices/identities/{identity_id}/realizations"):
        lambda i: ({"identity_id": i.named}, {"json": {"model": "piper", "voice": "x"}}),
    ("PUT", "/api/voices/identities/{identity_id}/realizations/{model:path}"):
        lambda i: ({"identity_id": i.named, "model": "kokoro"}, {"json": {"model": "kokoro", "voice": "af_bella"}}),
    ("DELETE", "/api/voices/identities/{identity_id}/realizations/{model:path}"):
        lambda i: ({"identity_id": i.named, "model": "kokoro"}, None),
    ("GET", "/api/profiles/{profile_id}"): lambda i: ({"profile_id": i.preset}, None),
    ("GET", "/api/profiles/{profile_id}/resolve"): lambda i: ({"profile_id": i.preset}, None),
    ("PUT", "/api/profiles/{profile_id}"):
        lambda i: ({"profile_id": i.preset}, {"json": {"name": "Bob's", "backend": "kokoro", "voice": "af_heart"}}),
    ("DELETE", "/api/profiles/{profile_id}"): lambda i: ({"profile_id": i.preset}, None),
    ("POST", "/api/profiles/{profile_id}/default"): lambda i: ({"profile_id": i.preset}, None),
    ("DELETE", "/api/history/{entry_id}"): lambda i: ({"entry_id": i.entry}, None),
    ("GET", "/api/conversations/{conversation_id}"): lambda i: ({"conversation_id": i.conversation}, None),
    ("POST", "/api/conversations/{conversation_id}/turns"):
        lambda i: ({"conversation_id": i.conversation}, {"json": {"speaker": "B", "text": "Bob's"}}),
    ("POST", "/api/conversations/{conversation_id}/turns/{turn_id}/move"):
        lambda i: ({"conversation_id": i.conversation, "turn_id": i.turn}, {"json": {"position": 0}}),
    ("DELETE", "/api/conversations/{conversation_id}/turns/{turn_id}"):
        lambda i: ({"conversation_id": i.conversation, "turn_id": i.turn}, None),
    ("POST", "/api/conversations/{conversation_id}/render"): lambda i: ({"conversation_id": i.conversation}, {"json": {}}),
    ("GET", "/api/conversations/{conversation_id}/audio"): lambda i: ({"conversation_id": i.conversation}, None),
    ("DELETE", "/api/conversations/{conversation_id}"): lambda i: ({"conversation_id": i.conversation}, None),
    ("GET", "/api/composer/render/{composition_id}/audio"): lambda i: ({"composition_id": i.mix}, None),
    ("DELETE", "/api/composer/render/{composition_id}"): lambda i: ({"composition_id": i.mix}, None),
    ("GET", "/v1/reader/documents/{document_id}"): lambda i: ({"document_id": i.document}, None),
    ("DELETE", "/v1/reader/documents/{document_id}"): lambda i: ({"document_id": i.document}, None),
    ("PUT", "/v1/reader/documents/{document_id}/progress"):
        lambda i: ({"document_id": i.document}, {"json": {"block_index": 1}}),
    ("POST", "/v1/reader/documents/{document_id}/render"):
        lambda i: ({"document_id": i.document}, {"json": {"from_block": 0, "model": "kokoro", "voice": "af_heart"}}),
    ("GET", "/v1/reader/documents/{document_id}/parts"):
        lambda i: ({"document_id": i.document}, {"params": {"from_block": 0, "model": "kokoro", "voice": "af_heart"}}),
    ("POST", "/v1/reader/documents/{document_id}/assistant"): lambda i: ({"document_id": i.document}, {"json": {}}),
    ("GET", "/v1/reader/assistant-jobs/{job_id}"): lambda i: ({"job_id": i.job}, None),
    ("DELETE", "/v1/reader/assistant-jobs/{job_id}"): lambda i: ({"job_id": i.job}, None),
    ("GET", "/v1/audio/jobs/{job_id}"): lambda i: ({"job_id": i.batch}, None),
    ("GET", "/v1/audio/jobs/{job_id}/result"): lambda i: ({"job_id": i.batch}, None),
    ("DELETE", "/v1/audio/jobs/{job_id}"): lambda i: ({"job_id": i.batch}, None),
    ("DELETE", "/api/auth/sessions/{session_id}"): lambda i: ({"session_id": i.session}, None),
    ("DELETE", "/api/auth/devices/{device_id}"): lambda i: ({"device_id": i.device}, None),
    ("DELETE", "/api/auth/tokens/{token_id}"): lambda i: ({"token_id": i.token}, None),
    ("PATCH", "/api/auth/passkeys/{passkey_id}"): lambda i: ({"passkey_id": i.passkey}, {"json": {"name": "Bob's"}}),
    ("DELETE", "/api/auth/passkeys/{passkey_id}"): lambda i: ({"passkey_id": i.passkey}, None),
}

# Ids that aren't an account's item, and why.
NOT_OWNED = {
    ("GET", "/static/v/{release}/{path:path}"): "the web app's own files",
    ("HEAD", "/static/v/{release}/{path:path}"): "the web app's own files",
    ("GET", "/v1/reader/media/{name}"): "a signed link; test_a_signed_reader_link_serves_only_its_owners_audio",
    ("HEAD", "/v1/reader/media/{name}"): "a signed link; test_a_signed_reader_link_serves_only_its_owners_audio",
    ("GET", "/api/auth/users/{user_id}/tokens"): "accounts, managed by admins",
    ("PATCH", "/api/auth/users/{user_id}"): "accounts, managed by admins",
    ("DELETE", "/api/auth/users/{user_id}"): "accounts, managed by admins",
    ("DELETE", "/api/auth/users/{user_id}/two-step"): "accounts, managed by admins",
    ("PUT", "/api/assistant/assistants/{assistant_id}"): "the AI assistants are the server's, defined by admins",
    ("DELETE", "/api/assistant/assistants/{assistant_id}"): "the AI assistants are the server's, defined by admins",
    ("POST", "/api/assistant/assistants/{assistant_id}/check"): "the AI assistants are the server's, defined by admins",
    ("POST", "/api/assistant/assistants/{assistant_id}/activate"):
        "every account picks one of the server's AI assistants; test_admins_define_the_ai_assistants_and_each_"
        "account_picks_its_own",
    ("GET", "/api/assistant/presets/{preset_id}"): "the AI presets are the server's, changed by admins",
    ("PUT", "/api/assistant/presets/{preset_id}"): "the AI presets are the server's, changed by admins",
    ("DELETE", "/api/assistant/presets/{preset_id}"): "the AI presets are the server's, changed by admins",
    ("GET", "/v1/models/{model:path}"): "models are shared",
    ("POST", "/api/ps/{model:path}"): "models are shared",
    ("DELETE", "/api/ps/{model:path}"): "models are shared",
    ("GET", "/api/models/{model_id:path}/status"): "models are shared",
    ("GET", "/api/models/{model_id:path}/progress"): "models are shared",
    ("POST", "/api/models/{model_id:path}/load"): "models are shared",
    ("POST", "/api/models/{model_id:path}/download"): "models are shared",
    ("POST", "/api/models/{model_id:path}/prefetch"): "models are shared",
    ("DELETE", "/api/models/{model_id:path}/artifacts"): "models are shared",
    ("DELETE", "/api/models/{model_id:path}"): "models are shared",
    ("POST", "/api/pull/{model:path}"): "models are shared",
    ("DELETE", "/api/voices/library-shared/{name}"): "the shared recordings, managed by admins",
}


def _id_routes(app) -> set[tuple[str, str]]:
    found = set()
    for route in app.routes:
        if isinstance(route, Mount) or "{" not in route.path:
            continue
        if isinstance(route, WebSocketRoute):
            found.add(("WS", route.path))
            continue
        for method in route.methods or ():
            found.add((method, route.path))
    return found


def test_every_route_that_takes_an_id_is_walked_or_says_why_not(world):
    routes = _id_routes(world.app)
    missing = sorted(routes - set(OWNED) - set(NOT_OWNED))
    assert not missing, f"routes with an id that no ownership test covers: {missing}"
    assert not (set(OWNED) | set(NOT_OWNED)) - routes, "an entry for a route the app doesn't have"


def _url(path: str, values: dict) -> str:
    def value(match):
        return str(values[match.group(1).split(":")[0]])

    return re.sub(r"\{([^}]+)\}", value, path)


@pytest.mark.parametrize("route", sorted(OWNED), ids=lambda route: f"{route[0]} {route[1]}")
def test_bob_gets_404_for_each_of_alices_items_and_hers_stay(world, route):
    items = alices_items(world)
    values, request = OWNED[route](items)
    method, path = route
    answer = world.bob.client.request(method, _url(path, values), **(request or {}))
    assert answer.status_code == 404, f"{method} {path}: {answer.status_code} {answer.text}"
    for secret in (SECRET, "Alice's"):
        assert secret not in answer.text
    # Alice's are as they were.
    alice = world.alice.client
    assert alice.get(f"/api/voices/library/{items.recording}").json()["transcript"] == SECRET
    assert alice.get(f"/api/profiles/{items.preset}").json()["name"] == "Alice's preset"
    voices = alice.get("/api/voices/identities?check_availability=false").json()["voices"]
    assert [(v["name"], [r["voice"] for r in v["realizations"]]) for v in voices if not v["shared"]] == [
        ("Alice's voice", ["af_heart"])]
    assert alice.get("/api/history").json()["total"] == 1
    conversation = alice.get(f"/api/conversations/{items.conversation}").json()
    assert [turn["text"] for turn in conversation["turns"]] == [SECRET] and conversation["render_output_path"]
    assert alice.get(f"/api/composer/render/{items.mix}/audio").status_code == 200
    assert alice.get(f"/v1/reader/documents/{items.document}").json()["progress"] is None
    assert alice.get(f"/v1/reader/assistant-jobs/{items.job}").json()["status"] == "done"
    assert alice.get(f"/v1/audio/jobs/{items.batch}").status_code == 200
    assert world.store.get_token(int(items.token)) is not None
    assert world.store.get_passkey(world.alice.id, int(items.passkey))["name"] == "Alice's key"


def test_lists_hold_only_the_callers_own(world):
    alices_items(world)
    bob = world.bob.client
    assert bob.get("/api/voices/library").json() == []
    assert [v for v in bob.get("/api/voices/identities?check_availability=false").json()["voices"] if not v["shared"]] == []
    assert [p for p in bob.get("/api/profiles").json()["profiles"] if not p["shared"]] == []
    assert bob.get("/api/history").json()["total"] == 0
    assert bob.get("/api/conversations").json()["total"] == 0
    assert bob.get("/api/composer/renders").json()["total"] == 0
    assert bob.get("/v1/reader/documents").json()["documents"] == []
    assert bob.get("/v1/reader/assistant-jobs").json()["jobs"] == []
    assert bob.get("/v1/audio/jobs").json() == {"jobs": [], "total": 0}


def test_an_admin_sees_no_one_elses_data_either(world):
    alices_items(world)
    admin = world.member("boss", role="admin").client
    assert admin.get("/api/history").json()["total"] == 0
    assert admin.get("/v1/reader/documents").json()["documents"] == []
    assert admin.get("/api/voices/library").json() == []


# ── Names are unique per account ─────────────────────────────────────────────


def test_names_are_unique_per_account_not_for_everyone(world):
    alice, bob = world.alice.client, world.bob.client
    for client in (alice, bob):
        assert client.post("/api/voices/identities", json={"name": "Narrator"}).status_code == 201
        assert client.post("/api/profiles", json={"name": "Reading", "backend": "kokoro", "voice": "af_heart"}).status_code == 201
        saved = client.post("/api/voices/library", data={"name": "mom"},
                            files={"audio": ("mom.wav", _wav(), "audio/wav")})
        assert saved.status_code == 201, saved.text
    assert alice.post("/api/voices/identities", json={"name": "narrator"}).status_code == 409
    assert alice.post("/api/profiles", json={"name": "Reading", "backend": "kokoro", "voice": "af_heart"}).status_code == 409


def test_the_recording_limit_is_per_account(world, monkeypatch):
    monkeypatch.setattr(world.library, "max_count", 1)
    for client in (world.alice.client, world.bob.client):
        assert client.post("/api/voices/library", data={"name": "one"},
                           files={"audio": ("a.wav", _wav(), "audio/wav")}).status_code == 201
    refused = world.alice.client.post("/api/voices/library", data={"name": "two"},
                                      files={"audio": ("a.wav", _wav(), "audio/wav")})
    assert refused.status_code == 422 and "full" in refused.text


def test_the_same_book_imported_by_two_accounts_is_two_documents(world):
    book = {"type": "text", "text": "# One\n\nThe same words.", "title": "Same"}
    first = world.alice.client.post("/v1/reader/documents", json=book)
    again = world.alice.client.post("/v1/reader/documents", json=book)
    other = world.bob.client.post("/v1/reader/documents", json=book)
    assert (first.status_code, again.status_code, other.status_code) == (201, 200, 201)
    assert again.json()["id"] == first.json()["id"], "the same account gets its own document back"
    assert other.json()["id"] != first.json()["id"], "another account gets a copy of its own"
    # Each reading position is its own.
    assert world.alice.client.put(f"/v1/reader/documents/{first.json()['id']}/progress",
                                  json={"block_index": 1}).status_code == 200
    assert world.bob.client.get(f"/v1/reader/documents/{other.json()['id']}").json()["progress"] is None
    assert world.bob.client.delete(f"/v1/reader/documents/{other.json()['id']}").status_code == 204
    assert world.alice.client.get(f"/v1/reader/documents/{first.json()['id']}").status_code == 200


# ── History: pruning and clearing are per account ────────────────────────────


def test_history_is_pruned_and_cleared_per_account(world, monkeypatch):
    monkeypatch.setattr(world.settings, "os_history_max_entries", 2)
    with acting_as(world.alice.id):
        for n in range(2):
            HistoryManager().log_stt("whisper", f"alice-{n}.wav", "Alice's")
    with acting_as(world.bob.id):
        for n in range(5):
            HistoryManager().log_stt("whisper", f"bob-{n}.wav", "Bob's")
    assert world.alice.client.get("/api/history").json()["total"] == 2, "Bob's entries pushed out none of Alice's"
    assert [e["input_filename"] for e in world.bob.client.get("/api/history").json()["items"]] == ["bob-4.wav", "bob-3.wav"]
    assert world.bob.client.delete("/api/history").json() == {"deleted": 2}
    assert world.alice.client.get("/api/history").json()["total"] == 2


# ── The AI assistants: admins define them, every account picks one ───────────

KEY = "admin-secret-key"


def _admin_client(w):
    return w.member("boss", role="admin").client


def test_admins_define_the_ai_assistants_and_each_account_picks_its_own(world):
    from src import assistant

    admin, alice, bob = _admin_client(world), world.alice.client, world.bob.client
    home = admin.post("/api/assistant/assistants", json={"name": "Home", "url": "http://home-ai.local:9000/v1",
                                                          "api_key": KEY, "extra_body": {"top_k": 20}}).json()
    work = admin.post("/api/assistant/assistants", json={"name": "Work", "url": "http://work-ai.local:9001/v1"}).json()
    mine = {"name": "Mine", "url": "http://member-chosen.local/v1"}
    for client in (alice, bob):
        assert client.post("/api/assistant/assistants", json=mine).status_code == 403
        assert client.put(f"/api/assistant/assistants/{home['id']}", json=mine).status_code == 403
        assert client.delete(f"/api/assistant/assistants/{home['id']}").status_code == 403
        assert client.post(f"/api/assistant/assistants/{home['id']}/check", json=mine).status_code == 403
        assert client.put("/api/assistant/connection", json=mine).status_code == 403
        assert client.delete("/api/assistant/connection").status_code == 403
        assert client.post("/api/assistant/connection/check", json=mine).status_code == 403
    listed = alice.get("/api/assistant/assistants").json()
    assert [(a["name"], a["host"], a["active"]) for a in listed["assistants"]] == [
        ("Home", "home-ai.local:9000", True), ("Work", "work-ai.local:9001", False)], "the first one is the default"
    assert all(set(a) == {"id", "name", "active", "enabled", "locked", "host", "model"} for a in listed["assistants"])
    for client in (alice, bob):
        for path in ("/api/assistant/assistants", "/api/assistant/connection", "/api/assistant"):
            text = client.get(path).text
            assert KEY not in text and "top_k" not in text and "http" not in text, (path, text)
    picked = alice.post(f"/api/assistant/assistants/{work['id']}/activate")
    assert picked.status_code == 200 and set(picked.json()) == {"id", "name", "active", "enabled", "locked", "host",
                                                                "model"}
    names = lambda: [c.get("/api/assistant").json()["assistant"]["name"] for c in (admin, alice, bob)]  # noqa: E731
    assert names() == ["Home", "Work", "Home"], "Alice's pick is hers alone"
    with acting_as(world.alice.id):
        assert assistant.get_client().host == "work-ai.local:9001"
    with acting_as(world.bob.id):
        assert assistant.get_client().host == "home-ai.local:9000"
    # An admin's pick is also the default of the accounts that haven't picked one.
    assert admin.post(f"/api/assistant/assistants/{work['id']}/activate").status_code == 200
    assert alice.post(f"/api/assistant/assistants/{home['id']}/activate").status_code == 200
    assert names() == ["Work", "Home", "Work"]
    with acting_as(world.bob.id):
        assert assistant.get_client().host == "work-ai.local:9001"
    # An admin's change reaches every account's client.
    assert admin.put(f"/api/assistant/assistants/{home['id']}", json={"url": "http://home-ai.local:9100/v1"}).status_code == 200
    with acting_as(world.alice.id):
        assert assistant.get_client().host == "home-ai.local:9100"
    # Deleting the one an account picked: it uses the default.
    assert admin.delete(f"/api/assistant/assistants/{home['id']}").status_code == 204
    assert names() == ["Work", "Work", "Work"]
    with acting_as(world.alice.id):
        assert assistant.get_client().host == "work-ai.local:9001"
    picks = json.loads((world.tmp_path / "assistant-choices.json").read_text())["active"]
    assert home["id"] not in picks.values() and work["id"] in picks.values()


def test_a_member_never_sees_the_env_connection_or_any_url_key_or_extra_body(world, monkeypatch):
    monkeypatch.setattr(world.settings, "os_assistant_api_key", "env-secret-key")
    monkeypatch.setattr(world.settings, "os_assistant_extra_body", '{"top_k": 7}')
    admin, bob = _admin_client(world), world.bob.client
    full = admin.get("/api/assistant/connection").json()
    assert (full["url"], full["extra_body"], full["api_key_set"]) == ("http://ai-server.local:8000/v1", {"top_k": 7}, True)

    def seen() -> str:
        return " ".join(bob.get(path).text for path in ("/api/assistant/assistants", "/api/assistant/connection",
                                                        "/api/assistant"))

    assert bob.get("/api/assistant/connection").json() == {"enabled": True, "locked": False,
                                                           "host": "ai-server.local:8000", "model": ""}
    # An admin's assistant that keeps following .env for its URL and extra body.
    assert admin.post("/api/assistant/assistants", json={"name": "Server AI", "model": "big"}).status_code == 201
    for text in (seen(),):
        assert "http" not in text and "env-secret-key" not in text and "top_k" not in text
    assert bob.get("/api/assistant/connection").json()["model"] == "big"


def test_the_lock_keeps_the_env_connection_for_everyone(world, monkeypatch):
    admin, bob = _admin_client(world), world.bob.client
    made = admin.post("/api/assistant/assistants", json={"name": "Saved", "url": "http://saved.local/v1"}).json()
    monkeypatch.setattr(world.settings, "os_assistant_connection_locked", True)
    for client in (admin, bob):
        assert client.post(f"/api/assistant/assistants/{made['id']}/activate").json()["error"]["code"] == "connection_locked"
        assert client.get("/api/assistant/assistants").json()["assistants"] == []
    assert admin.post("/api/assistant/assistants", json={"name": "New"}).status_code == 403
    assert bob.get("/api/assistant/connection").json()["host"] == "ai-server.local:8000"


def test_assistants_an_account_saved_for_itself_go_to_the_first_admin_or_stay_unused(world, caplog):
    folder = world.tmp_path / "assistant-connections"
    folder.mkdir()
    first_admin = world.store.first_admin()
    entry = lambda name, url: {"version": 2, "active": "a" * 32,  # noqa: E731
                               "assistants": [{"id": "a" * 32, "name": name, "url": url, "api_key": "k"}]}
    (folder / f"{first_admin['id']}.json").write_text(json.dumps(entry("Admin's AI", "http://admin-ai.local/v1")))
    (folder / f"{world.alice.id}.json").write_text(json.dumps(entry("Alice's own", "http://alice-own.local/v1")))
    import logging

    with caplog.at_level(logging.INFO):
        world.main.claim_legacy_data(world.settings)
        world.main.claim_legacy_data(world.settings)   # again: nothing more moves
    assert json.loads((world.tmp_path / "assistant-connection.json").read_text())["assistants"][0]["name"] == "Admin's AI"
    assert not (folder / f"{first_admin['id']}.json").exists()
    kept = folder / f"{world.alice.id}.json"
    assert json.loads(kept.read_text())["assistants"][0]["name"] == "Alice's own", "kept as it was"
    warnings = [r.getMessage() for r in caplog.records if str(kept) in r.getMessage()]
    assert warnings and "only admins add AI assistants" in warnings[0]
    listed = world.alice.client.get("/api/assistant/assistants").json()["assistants"]
    assert [a["name"] for a in listed] == ["Admin's AI"], "Alice's own file is not used"
    assert "alice-own" not in world.alice.client.get("/api/assistant").text
    ownership.remove_account_data(world.alice.id)
    assert not kept.exists(), "deleting the account removes it"


def _route_params(route) -> list[tuple[str, object]]:
    """Every parameter a route declares (path, query, header, cookie, body, form), and the fields of a body model,
    with their annotations."""
    found: list[tuple[str, object]] = []

    def add_model(model, prefix: str) -> None:
        for name, info in getattr(model, "model_fields", {}).items():
            found.append((f"{prefix}{info.alias or name}", info.annotation))
            nested = info.annotation
            if isinstance(nested, type) and hasattr(nested, "model_fields"):
                add_model(nested, f"{prefix}{name}.")

    def walk(dependant) -> None:
        for param in (*dependant.path_params, *dependant.query_params, *dependant.header_params,
                      *dependant.cookie_params, *dependant.body_params):
            annotation = param.field_info.annotation
            found.append((param.alias or param.name, annotation))
            if isinstance(annotation, type) and hasattr(annotation, "model_fields"):
                add_model(annotation, f"{param.alias or param.name}.")
        for sub in dependant.dependencies:
            walk(sub)

    walk(route.dependant)
    return found


ADDRESS_NAME = re.compile(r"(^|_|\.)(url|uri|urls|host|hostname|endpoint|address|server|base_url|api_base|origin)$", re.I)
# The members' routes with a free-form object in the body (a preset's TTS options, Ask AI's and a book job's
# fields): each reads only its own fields, and none is an address. The next test sends each one addresses.
FREE_FORM_BODIES = {
    ("POST", "/api/assistant/test"), ("POST", "/api/assistant/ask"), ("POST", "/api/profiles"),
    ("PUT", "/api/profiles/{profile_id}"), ("POST", "/v1/reader/documents/{document_id}/assistant"),
}
PROBE_HOST = "member-probe.localhost"
PROBE_URL = f"http://{PROBE_HOST}:9/v1"


def _member_routes(app):
    from fastapi.routing import APIRoute, APIWebSocketRoute

    from src.auth import policy

    for route in app.routes:
        if isinstance(route, Mount):
            continue
        methods = ["WS"] if isinstance(route, (WebSocketRoute, APIWebSocketRoute)) else sorted(route.methods or ())
        for method in methods:
            if policy.declared_policy(method, route.path) in (policy.PUBLIC, policy.SELF, policy.MEMBER):
                yield method, route, isinstance(route, (APIRoute, APIWebSocketRoute))


def test_no_route_a_member_may_call_takes_an_address(world):
    free_form = set()
    for method, route, declared in _member_routes(world.app):
        if not declared:
            continue
        for name, annotation in _route_params(route):
            assert not ADDRESS_NAME.search(name), f"{method} {route.path} takes {name!r}, an address"
            if annotation in (dict, Any) or getattr(annotation, "__origin__", None) is dict:
                free_form.add((method, route.path))
    assert free_form <= FREE_FORM_BODIES, sorted(free_form - FREE_FORM_BODIES)


def test_no_route_a_member_may_call_makes_the_server_contact_an_address_it_names(world, monkeypatch):
    import socket
    import urllib.request

    import httpx

    reached: list[str] = []
    real_getaddrinfo = socket.getaddrinfo

    def getaddrinfo(host, *args, **kwargs):
        reached.append(str(host))
        if PROBE_HOST in str(host):
            raise socket.gaierror("probe")
        return real_getaddrinfo(host, *args, **kwargs)

    # The server's own HTTP clients' transports (the test client has a transport of its own).
    async def async_send(self, request):
        reached.append(str(request.url))
        raise httpx.ConnectError("probe", request=request)

    def send(self, request):
        reached.append(str(request.url))
        raise httpx.ConnectError("probe", request=request)

    def opener_open(self, request, *args, **kwargs):
        reached.append(request if isinstance(request, str) else request.full_url)
        raise OSError("probe")

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", async_send)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", opener_open)
    addresses = {name: PROBE_URL for name in ("url", "base_url", "api_base", "endpoint", "host", "server",
                                              "address", "uri", "origin")}
    bob = world.bob.client
    tried = 0
    for method, route, _declared in _member_routes(world.app):
        if method in ("WS", "HEAD") or route.path in ("/api/auth/logout",):
            continue
        path = re.sub(r"\{([^}:]+)(:path)?\}", lambda m: PROBE_URL if m.group(2) else "x", route.path)
        if method not in ("POST", "PUT", "PATCH"):
            bob.request(method, path, params=addresses)
            tried += 1
            continue
        # Each address alone (a route that refuses an unknown field still sees the one it takes), then all of them
        # with the fields the speech, Ask AI and preset routes read.
        bodies = [{name: PROBE_URL} for name in addresses] + [{"name": "probe", "url": PROBE_URL}, {
            **addresses, "input": "hello", "model": PROBE_URL, "voice": PROBE_URL, "assistant": PROBE_URL,
            "overrides": {**addresses, "assistant": PROBE_URL}, "preset": "voice", "text": "hello"}]
        for body in bodies:
            bob.request(method, path, params=addresses, json=body)
            tried += 1
        # And as a form, with a file in each field an upload route reads.
        form = {**addresses, "model": PROBE_URL, "voice": PROBE_URL, "name": "probe", "input": "hello",
                "voice_library_ref": PROBE_URL}
        files = {field: ("probe.wav", _wav(), "audio/wav") for field in ("file", "audio", "reference_audio")}
        bob.request(method, path, params=addresses, data=form, files=files)
        tried += 1
    # A realtime session's AI settings, and a turn that asks the AI.
    with bob.websocket_connect("wss://testserver/v1/realtime", headers=ORIGIN) as socket:
        assert socket.receive_json()["type"] == "session.created"
        for block in ({**addresses, "assistant": PROBE_URL}, {"assistant": PROBE_URL}, {"url": PROBE_URL}):
            socket.send_json({"type": "session.update", "session": {"assistant": block, **addresses}})
            assert socket.receive_json()["type"] in ("error", "session.updated")
        socket.send_json({"type": "conversation.item.create", "item": {
            "type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]}})
        socket.send_json({"type": "response.create", "response": {"modalities": ["text"]}})
        for _ in range(40):   # the reply fails (the AI server is unreachable here) and the response ends
            if socket.receive_json()["type"] == "response.done":
                break
    assert tried > 60
    assert not [where for where in reached if PROBE_HOST in where], reached


# ── Ids in a body or a query ─────────────────────────────────────────────────


def test_composer_sources_are_the_callers_own(world):
    items = alices_items(world)
    for kind, item_id in (("recording", items.recording), ("conversation", items.conversation),
                          ("composition", items.mix)):
        refused = world.bob.client.post("/api/composer/render", json={"tracks": [{"source": {"kind": kind, "id": item_id}}]})
        assert refused.status_code == 404, refused.text
        assert refused.json()["error"]["message"] == f"Track 1: no {kind} {item_id!r}"
        mixed = world.alice.client.post("/api/composer/render", json={"tracks": [{"source": {"kind": kind, "id": item_id}}]})
        assert mixed.status_code == 200, mixed.text


def test_ask_ai_reads_only_the_callers_history_and_documents(world):
    items = alices_items(world)
    for source in ({"kind": "transcript", "history_id": items.entry}, {"kind": "document", "document_id": items.document}):
        answer = world.bob.client.post("/api/assistant/ask", json={"input": source})
        assert answer.status_code == 404, answer.text
        assert SECRET not in answer.text


def test_speech_with_another_accounts_named_voice_or_recording_is_refused(world):
    items = alices_items(world)
    for body in ({"model": "kokoro", "input": "hi", "voice": f"voice:{items.named}"},
                 {"model": "kokoro", "input": "hi", "voice": "af_heart", "voice_library_ref": items.recording}):
        answer = world.bob.client.post("/v1/audio/speech", json=body)
        assert answer.status_code == 404, answer.text
        assert SECRET not in answer.text


def test_a_conversation_turn_with_another_accounts_preset_does_not_speak_with_it(world):
    items = alices_items(world)
    bob = world.bob.client
    conversation = bob.post("/api/conversations", json={"name": "Bob's", "turns": [
        {"speaker": "B", "text": "hello", "profile_id": items.preset}]}).json()
    answer = bob.post(f"/api/conversations/{conversation['id']}/render", json={})
    assert answer.status_code == 400 and "preset is unavailable" in answer.text


def test_live_reader_and_realtime_refuse_another_accounts_voice(world, monkeypatch):
    import asyncio
    from unittest.mock import MagicMock

    from src.realtime.server import RealtimeSession

    items = alices_items(world)

    class Router:
        def sample_rate_for(self, _model):
            return 24000

        def synthesize(self, **_kwargs):
            raise AssertionError("nothing is spoken")

    monkeypatch.setattr(world.main, "tts_router", Router())
    monkeypatch.setattr(world.settings, "tts_live_enabled", True)
    with world.bob.client.websocket_connect("wss://testserver/v1/audio/speech/stream", headers=ORIGIN) as socket:
        assert socket.receive_json()["type"] == "session.created"
        socket.send_json({"type": "session.update", "session": {"model": "kokoro", "voice": "af_heart",
                                                                "voice_library_ref": items.recording}})
        error = socket.receive_json()
        assert error["type"] == "error" and "unavailable" in error["error"]["message"], error
        socket.send_json({"type": "session.update", "session": {"model": "kokoro", "voice": f"voice:{items.named}"}})
        error = socket.receive_json()
        assert error["type"] == "error" and "Named voice is unavailable" in error["error"]["message"], error
    # A realtime session speaks as its account: Alice's named voice is not one of Bob's.
    session = RealtimeSession(MagicMock(), MagicMock(), voice_library=world.library)
    with acting_as(world.bob.id), pytest.raises(ValueError, match="Named voice is unavailable"):
        asyncio.run(session._provider_voice("kokoro", f"voice:{items.named}"))
    with acting_as(world.alice.id):
        assert asyncio.run(session._provider_voice("kokoro", f"voice:{items.named}")) == ("af_heart", None)


# ── Signed Reader links ──────────────────────────────────────────────────────


def test_a_signed_reader_link_serves_only_its_owners_audio(world):
    items = alices_items(world)
    main = world.main
    part = world.tmp_path / "reader" / items.document / ("b" * 24 + ".mp3")
    part.parent.mkdir(parents=True)
    part.write_bytes(b"ID3 alice audio")
    with acting_as(world.alice.id):
        assert main.reader_store.save_part(part_id="b" * 24, document_id=items.document, first_block=0, last_block=0,
                                           model="kokoro", voice="af_heart", path=str(part), size=15, duration_ms=1,
                                           sentences=[])
    link = main.reader_signer.url("b" * 24, 600, world.alice.id)
    anonymous = TestClient(world.app, base_url="https://testserver")
    assert anonymous.get(link).content == b"ID3 alice audio", "the link is the credential"
    assert world.alice.client.get(link).status_code == 200
    assert world.bob.client.get(link).status_code == 404, "another signed-in account can't use it"
    forged = link.replace(f"u={world.alice.id}", f"u={world.bob.id}")
    assert anonymous.get(forged).status_code == 403, "the owner is signed into the link"
    bobs_link = main.reader_signer.url("b" * 24, 600, world.bob.id)
    assert anonymous.get(bobs_link).status_code == 404, "a link for Bob serves only Bob's parts"


# ── Shared slots: fairness, not ownership ────────────────────────────────────


def test_the_reader_render_job_of_one_account_never_replaces_anothers(world):
    renderer = world.main.reader_renderer
    renderer.stop()
    from src.reader.renderer import PartPlan, _Job

    with renderer._cond:
        renderer._jobs = {world.alice.id: _Job("doc-a", "kokoro", "af_heart", [PartPlan("pa", 0, 0)], world.alice.id)}
    world.alice.client.get("/api/history")  # a request: nothing to do with the job
    with renderer._cond:
        renderer._jobs[world.bob.id] = _Job("doc-b", "kokoro", "af_heart", [PartPlan("pb", 0, 0)], world.bob.id)
        assert set(renderer._jobs) == {world.alice.id, world.bob.id}
        first = renderer._next_part()
        second = renderer._next_part()
    assert {first[0].owner, second[0].owner} == {world.alice.id, world.bob.id}, "each account's part in turn"
    renderer._jobs.clear()


def test_the_live_reader_slot_answers_busy_naming_no_one(world, monkeypatch):
    from src.live_tts import server as live_server

    monkeypatch.setattr(world.settings, "tts_live_enabled", True)
    monkeypatch.setattr(world.settings, "tts_live_max_connections", 1)
    token, _ = live_server._admission.acquire(1)  # Alice's session holds the slot
    try:
        with world.bob.client.websocket_connect("wss://testserver/v1/audio/speech/stream", headers=ORIGIN) as socket:
            busy = socket.receive_json()
        assert busy["error"]["code"] == "session_busy"
        assert "alice" not in json.dumps(busy).lower()
        assert live_server._admission.active(), "Alice's session keeps its slot"
    finally:
        live_server._admission.release(token)


def test_a_book_job_of_another_account_can_not_be_cancelled(world):
    items = alices_items(world)
    assert world.bob.client.delete(f"/v1/reader/assistant-jobs/{items.job}").status_code == 404
    assert world.alice.client.get(f"/v1/reader/assistant-jobs/{items.job}").json()["status"] == "done"


# ── Deleting an account deletes its data ─────────────────────────────────────


def test_deleting_an_account_deletes_everything_it_saved_and_no_one_elses(world):
    alices_items(world)
    with acting_as(world.bob.id):
        HistoryManager().log_stt("whisper", "bob.wav", "Bob's")
        world.library.save("bob_voice", _wav())
    ownership.remove_account_data(world.alice.id)
    with acting_as(world.alice.id), pytest.raises(ownership.NoOwnerError):
        HistoryManager().log_stt("whisper", "late.wav", "saved after the delete")   # its id is refused now
    ownership._retired.discard(world.alice.id)   # to look at what is left under it
    with acting_as(world.alice.id):
        assert HistoryManager().list_entries()["total"] == 0
        assert world.library.list_voices() == []
        assert VoiceIdentityManager().list_all() == []
        assert [p for p in ProfileManager().list_all() if not p["shared"]] == []
        assert ConversationManager().list_all()["total"] == 0
        assert world.main.composer_manager.list_renders()["total"] == 0
        assert world.main.reader_store.list_documents() == []
        assert world.batch.list_jobs() == []
    assert not (world.tmp_path / "composer" / "render_alice.wav").exists()
    with acting_as(world.bob.id):
        assert HistoryManager().list_entries()["total"] == 1
        assert [v["name"] for v in world.library.list_voices()] == ["bob_voice"]


def test_a_new_account_never_gets_a_deleted_accounts_id(world):
    last = world.store.create_user("carol", "x", "member", now=time.time())
    world.store.delete_user(last["id"])
    assert world.store.create_user("dave", "x", "member", now=time.time())["id"] == last["id"] + 1


# ── Data from before accounts ────────────────────────────────────────────────

PRE_ACCOUNTS_SCHEMA = """
CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY);
CREATE TABLE voice_identities (id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE, created_at TEXT NOT NULL);
CREATE TABLE voice_realizations (id TEXT PRIMARY KEY, voice_identity_id TEXT NOT NULL REFERENCES voice_identities(id),
  model TEXT NOT NULL, voice TEXT NOT NULL, reference_audio_id TEXT, created_at TEXT NOT NULL, UNIQUE(voice_identity_id, model));
CREATE TABLE preset_imports (name TEXT PRIMARY KEY COLLATE NOCASE);
CREATE TABLE profiles (id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, backend TEXT NOT NULL, model TEXT, voice TEXT NOT NULL,
  speed REAL NOT NULL DEFAULT 1.0, format TEXT NOT NULL DEFAULT 'mp3', blend TEXT, reference_audio_id TEXT,
  voice_identity_id TEXT REFERENCES voice_identities(id), instructions TEXT, effects_json TEXT, options_json TEXT,
  is_default INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE history_entries (id TEXT PRIMARY KEY, type TEXT NOT NULL CHECK(type IN ('tts','stt')), created_at TEXT NOT NULL,
  model TEXT, voice TEXT, speed REAL, format TEXT, text_preview TEXT, full_text TEXT, input_filename TEXT, output_path TEXT,
  output_bytes INTEGER, streamed INTEGER NOT NULL DEFAULT 0, meta_json TEXT);
CREATE TABLE conversations (id TEXT PRIMARY KEY, name TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  render_output_path TEXT, meta_json TEXT);
CREATE TABLE conversation_turns (id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, turn_index INTEGER NOT NULL,
  speaker TEXT NOT NULL, profile_id TEXT, text TEXT NOT NULL, audio_path TEXT, duration_ms INTEGER, effects_json TEXT,
  created_at TEXT NOT NULL, FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE);
CREATE TABLE reader_documents (id TEXT PRIMARY KEY, title TEXT NOT NULL, author TEXT, source_type TEXT NOT NULL,
  content_hash TEXT NOT NULL UNIQUE, char_count INTEGER NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, meta_json TEXT);
CREATE TABLE reader_chapters (document_id TEXT NOT NULL REFERENCES reader_documents(id) ON DELETE CASCADE,
  chapter_index INTEGER NOT NULL, title TEXT NOT NULL, first_block INTEGER NOT NULL, block_count INTEGER NOT NULL,
  PRIMARY KEY (document_id, chapter_index));
CREATE TABLE reader_blocks (document_id TEXT NOT NULL REFERENCES reader_documents(id) ON DELETE CASCADE,
  block_index INTEGER NOT NULL, chapter_index INTEGER NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL,
  sentences_json TEXT NOT NULL, PRIMARY KEY (document_id, block_index));
CREATE TABLE reader_progress (document_id TEXT PRIMARY KEY REFERENCES reader_documents(id) ON DELETE CASCADE,
  block_index INTEGER NOT NULL, offset_ms INTEGER NOT NULL DEFAULT 0, model TEXT, voice TEXT, speed REAL NOT NULL DEFAULT 1.0,
  updated_at TEXT NOT NULL);
CREATE TABLE assistant_jobs (id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES reader_documents(id) ON DELETE CASCADE,
  preset_id TEXT NOT NULL, settings_json TEXT NOT NULL, first_chapter INTEGER, last_chapter INTEGER, title TEXT NOT NULL,
  status TEXT NOT NULL, error TEXT, error_message TEXT, result_document_id TEXT REFERENCES reader_documents(id) ON DELETE SET NULL,
  created TEXT NOT NULL, updated TEXT NOT NULL, first_block INTEGER, last_block INTEGER);
CREATE TABLE compositions (id TEXT PRIMARY KEY, name TEXT, sample_rate INTEGER NOT NULL DEFAULT 24000,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL, render_output_path TEXT, tracks_json TEXT, meta_json TEXT);
INSERT INTO schema_migrations VALUES (6), (7), (8);
INSERT INTO voice_identities VALUES ('v-1', 'Grandpa', '2026');
INSERT INTO voice_realizations VALUES ('r-1', 'v-1', 'kokoro', 'am_puck', 'grandpa', '2026');
INSERT INTO preset_imports VALUES ('Will'), ('Female');
INSERT INTO profiles (id, name, backend, model, voice, speed, format, effects_json, is_default, created_at, updated_at)
  VALUES ('p-will', 'Will', 'kokoro', 'kokoro', 'am_puck(1)+am_liam(1)+am_onyx(0.5)', 1.2, 'mp3', '[]', 0, '2026', '2026'),
         ('p-female', 'Female', 'kokoro', 'kokoro', 'af_jessica(1)+af_heart(1)', 1.0, 'mp3', '[]', 1, '2026', '2026-11'),
         ('p-own', 'Mine', 'kokoro', 'kokoro', 'af_heart', 1.0, 'mp3', '[]', 0, '2026', '2026');
INSERT INTO history_entries (id, type, created_at, full_text) VALUES ('h-1', 'stt', '2026', 'before accounts');
INSERT INTO conversations VALUES ('c-1', 'Old script', '2026', '2026', NULL, '{}');
INSERT INTO conversation_turns VALUES ('t-1', 'c-1', 0, 'A', NULL, 'hello', NULL, NULL, '[]', '2026');
INSERT INTO reader_documents VALUES ('d-1', 'Old book', NULL, 'text', 'hash-1', 5, '2026', '2026', '{}');
INSERT INTO reader_chapters VALUES ('d-1', 0, 'One', 0, 1);
INSERT INTO reader_blocks VALUES ('d-1', 0, 0, 'paragraph', 'hello', '[[0, 5]]');
INSERT INTO reader_progress VALUES ('d-1', 0, 1500, 'kokoro', 'af_heart', 1.0, '2026');
INSERT INTO assistant_jobs (id, document_id, preset_id, settings_json, title, status, created, updated)
  VALUES ('j-1', 'd-1', 'book', '@BOOK@', 'Old job', 'done', '2026', '2026');
INSERT INTO compositions VALUES ('m-1', 'Old mix', 24000, '2026', '2026', NULL, '[]', '{}');
"""


def test_data_from_before_accounts_goes_to_the_first_admin_once_and_nothing_is_lost(world, caplog):
    tmp = world.tmp_path
    storage.close()
    from src.reader import store as reader_store_module
    reader_store_module.close()
    old_db = tmp / "studio.db"
    for suffix in ("", "-wal", "-shm"):
        Path(f"{old_db}{suffix}").unlink(missing_ok=True)
    from src.assistant import presets as assistant_presets

    book = json.dumps(assistant_presets.effective("book", None, purpose="book").to_dict()).replace("'", "''")
    with sqlite3.connect(old_db) as db:
        db.executescript(PRE_ACCOUNTS_SCHEMA.replace("@BOOK@", book))
    db.close()
    # The library's own folder and the one assistant file, as a server from before accounts keeps them.
    (tmp / "voices" / "grandpa.audio.wav").write_bytes(_wav())
    (tmp / "voices" / "grandpa.meta.json").write_text(json.dumps({"name": "grandpa", "content_type": "audio/wav"}))
    (tmp / "assistant-connection.json").write_text(json.dumps(
        {"version": 2, "active": "f" * 32, "assistants": [{"id": "f" * 32, "name": "Old AI", "url": "http://old.local/v1"}]}))
    with sqlite3.connect(tmp / "batch_jobs.db") as db:
        db.execute("DROP TABLE batch_jobs")
        db.execute("CREATE TABLE batch_jobs (job_id TEXT PRIMARY KEY, status TEXT NOT NULL DEFAULT 'queued', "
                   "created_at REAL NOT NULL, started_at REAL, finished_at REAL, payload TEXT NOT NULL)")
        db.execute("INSERT INTO batch_jobs VALUES ('b-1', 'done', 1.0, NULL, NULL, '{\"model\": \"whisper\"}')")
    db.close()
    world.batch._conn.close()
    world.batch._conn = None
    world.batch._init_db()
    first_admin = world.store.first_admin()   # the first admin, made with the first account
    assert first_admin["username"] == "admin"
    owner_token = accounts.new_token()
    world.store.create_token(user_id=first_admin["id"], name="t", token_hash=accounts.token_hash(owner_token),
                             prefix=owner_token[:11], now=time.time(), expires_at=None)
    world.store.update_user(first_admin["id"], must_change_password=0)
    owner = TestClient(world.app, base_url="https://testserver",
                       headers={**ORIGIN, "Authorization": f"Bearer {owner_token}"})
    main = world.main

    storage.init_db()
    assert ProfileManager().get("p-own") is None, "until it is claimed, nobody's"
    import logging
    presets = [{"name": "Will", "voice": "am_puck(1)+am_liam(1)+am_onyx(0.5)", "speed": 1.2},
               {"name": "Female", "voice": "af_jessica(1)+af_heart(1)", "speed": 1.2}]
    monkey = pytest.MonkeyPatch()
    monkey.setattr(main.tts_service, "load_voice_presets", lambda: presets)
    try:
        with caplog.at_level(logging.INFO, logger="open-speech"):
            main.claim_legacy_data(world.settings)
            main.profile_manager.import_presets(presets)
            main.claim_legacy_data(world.settings)  # again: nothing more moves
    finally:
        monkey.undo()
    lines = [record.getMessage() for record in caplog.records if "Saved before accounts" in record.getMessage()]
    assert len(lines) == 1, lines
    assert "'admin'" in lines[0] and "1 history_entries" in lines[0] and "1 recordings" in lines[0]
    assert [e["full_text"] for e in owner.get("/api/history").json()["items"]] == ["before accounts"]
    assert owner.get("/api/conversations/c-1").json()["turns"][0]["text"] == "hello"
    document = owner.get("/v1/reader/documents/d-1").json()
    assert document["progress"]["offset_ms"] == 1500 and document["blocks"][0]["text"] == "hello"
    assert owner.get("/v1/reader/assistant-jobs/j-1").json()["title"] == "Old job"
    assert owner.get("/api/composer/renders").json()["items"][0]["name"] == "Old mix"
    assert [v["name"] for v in owner.get("/api/voices/library").json()] == ["grandpa"]
    assert owner.get("/v1/audio/jobs/b-1").status_code == 200
    assert [a["name"] for a in owner.get("/api/assistant/assistants").json()["assistants"]] == ["Old AI"]
    assert [a["name"] for a in world.bob.client.get("/api/assistant/assistants").json()["assistants"]] == ["Old AI"], \
        "the AI assistants are the server's: every account picks from them"
    voices = owner.get("/api/voices/identities?check_availability=false").json()["voices"]
    assert ("Grandpa", False) in [(v["name"], v["shared"]) for v in voices]
    profiles = {p["name"]: p for p in owner.get("/api/profiles").json()["profiles"]}
    assert profiles["Mine"]["shared"] is False
    # "Will" is still as imported: it is now the shared one. "Female" was changed: it stays the owner's (and is its
    # default), and the original is imported again as the shared one.
    assert profiles["Will"]["shared"] is True
    female = [p for p in owner.get("/api/profiles").json()["profiles"] if p["name"] == "Female"]
    assert sorted(p["shared"] for p in female) == [False, True]
    assert owner.get("/api/profiles").json()["default_profile_id"] == "p-female"
    # Bob sees the shared presets, and nothing of the owner's.
    bob_profiles = world.bob.client.get("/api/profiles").json()["profiles"]
    assert sorted((p["name"], p["shared"]) for p in bob_profiles) == [("Female", True), ("Will", True)]
    assert world.bob.client.get("/v1/reader/documents/d-1").status_code == 404
    assert (tmp / "assistant-connection.json").exists() and not (tmp / "voices" / "grandpa.meta.json").exists()
    with storage.snapshot() as db:
        assert db.execute("SELECT COUNT(*) FROM profiles WHERE owner_id = ?", (LEGACY_OWNER,)).fetchone()[0] == 0


def test_an_imported_preset_deleted_before_accounts_stays_deleted(world):
    presets = [{"name": "Will", "voice": "am_puck", "speed": 1.2}, {"name": "Female", "voice": "af_heart"}]
    with storage.transaction() as db:
        db.execute("INSERT INTO preset_imports VALUES ('Will')")   # imported before accounts, deleted since
    manager = ProfileManager()
    for _ in range(2):   # the first start with accounts, and the next
        assert manager.share_unchanged_imports(presets) == 0
        manager.import_presets(presets)
    with acting_as(world.alice.id):
        assert [(p["name"], p["shared"]) for p in manager.list_all()] == [("Female", True)]


def test_an_admin_deletes_a_shared_preset_and_a_shared_named_voice_and_a_member_cannot(world):
    presets = [{"name": "Will", "voice": "am_puck", "speed": 1.2}]
    ProfileManager().import_presets(presets)
    admin, bob = world.member("root", "admin").client, world.bob.client
    shared = next(p for p in bob.get("/api/profiles").json()["profiles"] if p["shared"])
    voice_id = shared["voice_identity_id"]
    assert voice_id and bob.post(f"/api/profiles/{shared['id']}/default").status_code == 200
    with acting_as(world.bob.id):
        own = ProfileManager().create(name="Bob's Will", backend="kokoro", model="kokoro", voice="", speed=1.0,
                                      format="mp3", blend=None, reference_audio_id=None, effects=[],
                                      voice_identity_id=voice_id)
    for refused in (bob.delete(f"/api/profiles/{shared['id']}"), bob.delete(f"/api/voices/identities/{voice_id}"),
                    admin.patch(f"/api/voices/identities/{voice_id}", json={"name": "Mine now"})):
        assert refused.status_code == 403 and refused.json()["error"]["code"] == "shared_read_only", refused.text
    assert bob.get("/api/profiles").json()["default_profile_id"] == shared["id"]

    assert admin.delete(f"/api/voices/identities/{voice_id}").status_code == 200
    assert bob.get("/api/voices/identities?check_availability=false").json()["voices"] == []
    for profile_id in (own["id"], shared["id"]):   # every account's presets that used it keep its recipe
        kept = bob.get(f"/api/profiles/{profile_id}").json()
        assert (kept["voice_identity_id"], kept["voice"]) == (None, "am_puck")

    assert admin.delete(f"/api/profiles/{shared['id']}").status_code == 204
    listed = bob.get("/api/profiles").json()
    assert [p["name"] for p in listed["profiles"]] == ["Bob's Will"] and listed["default_profile_id"] is None
    ProfileManager().import_presets(presets)
    assert [p["name"] for p in bob.get("/api/profiles").json()["profiles"]] == ["Bob's Will"], "it stays deleted"


# ── What a deleted account left behind ───────────────────────────────────────


def _rows_of(owner: int) -> dict[str, int]:
    with storage.snapshot() as db:
        return {table: db.execute(f"SELECT COUNT(*) FROM {table} WHERE owner_id = ?", (owner,)).fetchone()[0]
                for table in ("history_entries", "conversations", "profiles", "voice_identities", "compositions",
                              "reader_documents", "assistant_jobs")}


def test_startup_deletes_what_a_deleted_account_left_and_nothing_of_anyone_elses(world, caplog):
    import logging

    alices_items(world)
    with acting_as(world.bob.id):
        HistoryManager().log_stt("whisper", "bob.wav", "Bob's")
        world.library.save("bob_voice", _wav())
    # The account goes, and the server stops before its data does.
    world.store.delete_user(world.alice.id)
    assert any(_rows_of(world.alice.id).values())
    with caplog.at_level(logging.INFO):
        left = world.main.sweep_deleted_accounts(world.settings)
    assert left > 0 and any("left by 1 deleted accounts" in r.getMessage() for r in caplog.records), caplog.text
    assert not any(_rows_of(world.alice.id).values()), _rows_of(world.alice.id)
    assert world.batch._get_conn().execute("SELECT COUNT(*) FROM batch_jobs WHERE owner_id = ?",
                                           (world.alice.id,)).fetchone()[0] == 0
    assert not (world.tmp_path / "voices" / "users" / str(world.alice.id)).exists()
    assert not (world.tmp_path / "composer" / "render_alice.wav").exists()
    assert world.main.sweep_deleted_accounts(world.settings) == 0, "again: nothing is left"
    assert _rows_of(world.bob.id)["history_entries"] == 1
    with acting_as(world.bob.id):
        assert [v["name"] for v in world.library.list_voices()] == ["bob_voice"]
    with acting_as(world.alice.id), pytest.raises(ownership.NoOwnerError):
        HistoryManager().log_stt("whisper", "late.wav", "a request still running")


# ── The speech cache, the batch queue and the book jobs are per account ─────


def test_one_accounts_cached_speech_is_never_another_accounts(world, monkeypatch, tmp_path):
    from unittest.mock import MagicMock

    from src.cache.tts_cache import TTSCache

    router = MagicMock()
    router.loaded_models.return_value = []
    router.synthesize.side_effect = lambda **kwargs: iter([np.full(2400, 0.2, dtype=np.float32)])
    monkeypatch.setattr(world.main, "tts_router", router)
    monkeypatch.setattr(world.main, "tts_cache", TTSCache(cache_dir=str(tmp_path / "cache"), max_size_mb=10, enabled=True))
    monkeypatch.setattr(world.settings, "tts_cache_enabled", True)
    monkeypatch.setattr(world.settings, "tts_model", "kokoro")
    body = {"model": "kokoro", "input": SECRET, "voice": "af_heart", "response_format": "wav"}
    first = world.alice.client.post("/v1/audio/speech", json=body)
    again = world.alice.client.post("/v1/audio/speech", json=body)
    bobs = world.bob.client.post("/v1/audio/speech", json=body)
    assert (first.status_code, again.status_code, bobs.status_code) == (200, 200, 200)
    assert again.headers.get("X-Cache") == "HIT"
    assert bobs.headers.get("X-Cache") != "HIT", "Bob can't hear, or tell, that Alice said it"
    assert router.synthesize.call_count == 2
    assert TTSCache.make_key("hi", "v", 1.0, "wav", "kokoro", owner=1) != TTSCache.make_key(
        "hi", "v", 1.0, "wav", "kokoro", owner=2)


def test_the_batch_queue_limit_is_per_account_and_says_only_the_callers_count(world, monkeypatch):
    import asyncio
    from unittest.mock import MagicMock

    from fastapi import HTTPException

    from src.batch.worker import BatchWorker
    from src.services.batch import _reject_if_busy

    worker = BatchWorker(world.batch, MagicMock(), max_concurrent=1)
    limits = SimpleNamespace(os_batch_max_pending=2)

    async def fill() -> None:
        with acting_as(world.alice.id):
            for n in range(2):
                await worker.submit(f"alice-{n}", [], {})
        assert (worker.pending(world.alice.id), worker.pending(world.bob.id)) == (2, 0)
        with acting_as(world.alice.id), pytest.raises(HTTPException) as refused:
            _reject_if_busy(worker, limits)
        assert refused.value.status_code == 429 and "You have 2 batch jobs" in refused.value.detail
        with acting_as(world.bob.id):
            _reject_if_busy(worker, limits)   # Alice's jobs leave Bob's room as it was
        for task in list(worker._tasks.values()):
            task.cancel()
        await asyncio.gather(*worker._tasks.values(), return_exceptions=True)

    asyncio.run(fill())
    assert worker.pending(world.alice.id) == 0


def test_book_jobs_of_two_accounts_take_turns(world, monkeypatch):
    import asyncio

    from src import assistant
    from src.assistant import presets as assistant_presets
    from src.auth.ownership import current_owner
    from src.reader import assistant_jobs
    from tests.test_reader_assistant import FakeAI

    fake = FakeAI()
    asked: list[tuple[int, str]] = []
    real_reply = fake.reply

    async def reply(messages, settings):
        asked.append((current_owner(), messages[-1]["content"]))
        return await real_reply(messages, settings)

    fake.reply = reply
    monkeypatch.setattr(assistant, "get_client", lambda *_args, **_kwargs: fake)
    with acting_as(world.alice.id):
        alices, _ = world.main.reader_store.save_document(parse_pasted(
            "# A1\n\nAlice one.\n\n# A2\n\nAlice two.\n\n# A3\n\nAlice three.", title="Alice's"))
    with acting_as(world.bob.id):
        bobs, _ = world.main.reader_store.save_document(parse_pasted("# B1\n\nBob one.\n\n# B2\n\nBob two.", title="Bob's"))
    book = assistant_presets.effective("book", None, purpose="book")

    async def scenario() -> None:
        runner = assistant_jobs.AssistantJobs(lambda: world.main.reader_store)
        fake.hold(lambda text: "Alice one" in text)
        with acting_as(world.alice.id):
            alice_job = (await runner.start(alices, book))["id"]
        while not fake.waiting.is_set():
            await asyncio.sleep(0.01)
        with acting_as(world.bob.id):
            bob_job = (await runner.start(bobs, book))["id"]
        fake.release()
        for owner, job_id in ((world.alice.id, alice_job), (world.bob.id, bob_job)):
            for _ in range(1000):
                with acting_as(owner):
                    if runner.view(job_id)["status"] in ("done", "failed", "cancelled"):
                        break
                await asyncio.sleep(0.01)
            with acting_as(owner):
                assert runner.view(job_id)["status"] == "done", runner.view(job_id)
        await runner.stop()

    asyncio.run(scenario())
    assistant._close_callbacks.clear()
    owners = [owner for owner, _text in asked]
    a, b = world.alice.id, world.bob.id
    assert owners == [a, b, a, b, a], asked


def test_background_work_keeps_the_accounts_role(world, monkeypatch):
    from src.auth.core import serving_a_member

    with acting_as(world.alice.id):
        assert serving_a_member(), "a member's work in the background is a member's"
        assert ownership.current_role() == "member"
    assert ownership.current_role() == "member", "work for no signed-in account is a member's"
    with acting_as(world.alice.id, "admin"):
        assert not serving_a_member()
    renderer = world.main.reader_renderer
    monkeypatch.setattr(renderer, "_ensure_thread", lambda: None)
    with acting_as(world.alice.id):
        document_id, _ = world.main.reader_store.save_document(parse_pasted("# One\n\nWords.", title="Alice's"))
        renderer.request(document_id, 0, "kokoro", "af_heart")
    assert renderer._jobs[world.alice.id].role == "member", "a Reader render runs with the member's limits"
    renderer._jobs.clear()


# ── Shared presets that name a recording ─────────────────────────────────────


def test_only_recordings_from_before_accounts_are_shared_once_and_an_admin_can_delete_one(world, monkeypatch, caplog):
    import logging

    root = world.library.library_path
    for name in ("grandpa", "old_private"):   # the library's own folder, as a server from before accounts keeps it
        (root / f"{name}.audio.wav").write_bytes(_wav())
        (root / f"{name}.meta.json").write_text(json.dumps(
            {"name": name, "content_type": "audio/wav", "transcript": f"{name}'s words"}))
    first_admin = world.store.first_admin()
    with acting_as(first_admin["id"], "admin"):
        world.library.save("narrator", _wav(), transcript="The admin's private words")
    presets = [{"name": "Grandpa reads", "voice": "af_heart", "reference_audio_id": "grandpa"},
               {"name": "Narrator", "voice": "af_heart", "reference_audio_id": "narrator"}]
    monkeypatch.setattr(world.main.tts_service, "load_voice_presets", lambda: presets)
    with caplog.at_level(logging.INFO):
        world.main.claim_legacy_data(world.settings)
        world.main.profile_manager.import_presets(presets)
    assert [r.getMessage() for r in caplog.records if "now shared with every account" in r.getMessage()] == [
        "Voice library: 'grandpa', a recording from before accounts that a shared preset names, is now shared with "
        "every account (an admin can delete it: DELETE /api/voices/library-shared/{name})"]
    with acting_as(first_admin["id"], "admin"):   # a recording saved later, that a shared preset names
        world.library.save("later", _wav(), transcript="Saved after accounts")
    presets.append({"name": "Later", "voice": "af_heart", "reference_audio_id": "later"})
    (root / "late_root.audio.wav").write_bytes(_wav())   # and a file put in the library's own folder since
    (root / "late_root.meta.json").write_text(json.dumps({"name": "late_root", "content_type": "audio/wav"}))
    presets.append({"name": "Late root", "voice": "af_heart", "reference_audio_id": "late_root"})
    world.main.claim_legacy_data(world.settings)   # the next start: the migration ran once
    world.main.profile_manager.import_presets(presets)
    bob = world.bob.client
    seen = bob.get("/api/voices/library/grandpa")
    assert seen.status_code == 200 and seen.json()["shared"] is True and seen.json()["transcript"] == "grandpa's words"
    for private in ("narrator", "later", "old_private", "late_root"):
        assert bob.get(f"/api/voices/library/{private}").status_code == 404, private
        assert bob.get(f"/api/voices/library/{private}/audio").status_code == 404, private
    assert bob.get("/api/voices/library").json() == [], "not among Bob's own"
    assert bob.patch("/api/voices/library/grandpa", json={"transcript": "Bob's"}).status_code == 404
    assert bob.delete("/api/voices/library/grandpa").status_code == 404
    assert bob.get("/api/voices/library-shared").status_code == 403
    assert bob.delete("/api/voices/library-shared/grandpa").status_code == 403
    admin = world.member("boss", role="admin").client
    with acting_as(world.bob.id):   # Bob's own preset that reads the shared recording is his: not listed
        world.main.profile_manager.create(name="Bob's grandpa", backend="kokoro", model="kokoro", voice="af_heart",
                                          speed=1.0, format="wav", blend=None, reference_audio_id="grandpa",
                                          effects=[], voice_identity_id=None)
    listed = admin.get("/api/voices/library-shared").json()["voices"]
    assert [v["name"] for v in listed] == ["grandpa"]
    assert listed[0]["size_bytes"] == len(_wav()) and listed[0]["duration_s"] == 0.3, "also without them in its metadata"
    used_by = listed[0]["used_by"]
    assert {"kind": "preset", "name": "Grandpa reads"} in [{"kind": u["kind"], "name": u["name"]} for u in used_by]
    assert all(u["kind"] in ("preset", "voice") and u["id"] for u in used_by)
    assert "Bob's grandpa" not in json.dumps(listed)
    assert admin.delete("/api/voices/library-shared/grandpa").status_code == 204
    assert admin.get("/api/voices/library-shared").json()["voices"] == []
    assert admin.delete("/api/voices/library-shared/grandpa").status_code == 404
    assert bob.get("/api/voices/library/grandpa").status_code == 404
    with acting_as(first_admin["id"], "admin"):
        assert [v["name"] for v in world.library.list_voices()] == [
            "grandpa", "late_root", "later", "narrator", "old_private"], \
            "the first admin's own copies stay"


# ── Signing in and separation stay on ────────────────────────────────────────

# Headers a proxy or a client could send to claim to be someone, or to ask for no sign-in.
CLAIMS = {
    "X-Forwarded-User": "alice", "X-Remote-User": "alice", "Remote-User": "alice", "X-User": "alice",
    "X-Auth-Request-User": "alice", "X-Authenticated-User": "alice", "X-Forwarded-Email": "alice@example.com",
    "X-User-Id": "ALICE", "X-Owner-Id": "ALICE", "X-Api-Key": "anything", "X-Auth-Mode": "none", "X-Auth": "off",
}
# Settings that are about who is signed in or where a request comes from, with the most open value each takes.
OPEN_VALUES = {
    "os_cors_origins": "*", "os_ws_allowed_origins": "*", "os_allowed_hosts": "*", "os_auth_failure_limit": 0,
    "os_trusted_proxy_hops": 5, "os_session_idle_days": 3650, "os_session_max_days": 3650,
}
REVIEWED = {"os_auth_db_path", "os_auth_key_path", "os_host", "os_wyoming_host", "os_ssl_keyfile", "os_trust_proxy",
            "os_assistant_api_key", "os_assistant_max_tokens_field", "os_assistant_max_tokens"}


def test_no_setting_header_or_mode_turns_signing_in_or_separation_off(world, monkeypatch):
    from src.config import Settings

    with acting_as(world.alice.id):
        HistoryManager().log_stt("whisper", "alice.wav", SECRET)
    claims = {name: value.replace("ALICE", str(world.alice.id)) for name, value in CLAIMS.items()}
    nobody = TestClient(world.app, base_url="https://testserver", headers=ORIGIN)
    as_alice = {"owner_id": world.alice.id, "user_id": world.alice.id, "user": "alice", "auth": "none"}

    def still_on(what: str) -> None:
        assert nobody.get("/api/history", headers=claims, params=as_alice).status_code == 401, what
        seen = world.bob.client.get("/api/history", headers=claims, params=as_alice)
        assert seen.status_code == 200 and seen.json()["total"] == 0 and SECRET not in seen.text, what

    still_on("as configured")
    # Every on/off setting, both ways.
    flags = [name for name, field in Settings.model_fields.items() if field.annotation is bool]
    assert len(flags) > 20
    for name in flags:
        before = getattr(world.settings, name)
        setattr(world.settings, name, not before)
        try:
            still_on(name)
        finally:
            setattr(world.settings, name, before)
    for name, value in OPEN_VALUES.items():
        before = getattr(world.settings, name)
        setattr(world.settings, name, value)
        try:
            still_on(name)
        finally:
            setattr(world.settings, name, before)
    # A setting about signing in, accounts or owners is one of those, or reviewed here.
    about = {name for name in Settings.model_fields
             if re.search(r"(^|_)(auth|login|sign\w*|anon\w*|users?|owners?|public|tokens?|sessions?|trust\w*|keys?|"
                          r"keyfile|cors|origins?|hosts?|proxy|mode)(_|$)", name)}
    assert about <= set(OPEN_VALUES) | REVIEWED | set(flags), sorted(about - set(OPEN_VALUES) - REVIEWED - set(flags))
    # Environment variables that would turn it off elsewhere are no setting here: none changes any.
    baseline = Settings().model_dump()
    for env in ("OS_AUTH_MODE", "OS_AUTH_REQUIRED", "OS_AUTH_DISABLED", "OS_DISABLE_AUTH", "OS_NO_AUTH",
                "OS_SINGLE_USER", "OS_MULTI_USER", "OS_ANONYMOUS", "OS_PUBLIC", "OS_LOGIN_REQUIRED", "OS_API_KEY",
                "OS_SHARED_DATA", "OS_OWNERSHIP", "OS_AUTH", "AUTH_DISABLED"):
        monkeypatch.setenv(env, "off")
    assert Settings().model_dump() == baseline
