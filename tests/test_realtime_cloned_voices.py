"""Cloned voices in realtime: a named voice whose version clones a recording speaks with that recording."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from tests.test_realtime import (
    _assistant_session,
    _FakeAssistant,
    _reply,
    _say,
    _TextRecordingRouter,
    assistant_env,  # noqa: F401 (fixture)
)


class _Library:
    def __init__(self):
        self.reads = []

    def get(self, name):
        self.reads.append(name)
        if name != "will_clone":
            raise KeyError(name)
        return b"RIFF-will", {"transcript": "Hi, it's me."}


@pytest.mark.asyncio
async def test_a_cloned_named_voice_speaks_with_its_recording_read_once(assistant_env):  # noqa: F811
    fake = _FakeAssistant(_reply("First answer."), _reply("Second answer."))
    router = _TextRecordingRouter()
    session = await _assistant_session(fake, router=router)
    session.voice_library = library = _Library()
    resolve = patch("src.realtime.server.resolve_named_voice", return_value=("will_clone", "will_clone"))
    try:
        with resolve:
            await session.handle_event({"type": "session.update", "session": {
                "model": "breeze/tts-2", "audio": {"output": {"voice": "voice:will"}},
            }})
            await _say(session, "Hello")
            await _say(session, "Again")
    finally:
        await session.close()

    spoken = [r for r in router.requests if r.get("model") == "breeze/tts-2"]
    assert spoken, router.requests
    assert all(r["reference_audio"] == b"RIFF-will" and r["clone_transcript"] == "Hi, it's me." for r in spoken)
    assert all(r["voice"] == "will_clone" for r in spoken)
    assert library.reads == ["will_clone"], "the recording is read once per session"
    assert not [e for e in session.ws.of_type("error") if "realtime yet" in e["error"]["message"]]


@pytest.mark.asyncio
async def test_a_cloned_voice_whose_recording_is_gone_fails_the_response_with_a_reason(assistant_env):  # noqa: F811
    fake = _FakeAssistant(_reply("Unused."))
    router = _TextRecordingRouter()
    session = await _assistant_session(fake, router=router)
    session.voice_library = _Library()
    resolve = patch("src.realtime.server.resolve_named_voice", return_value=("gone", "gone"))
    try:
        with resolve:
            await session.handle_event({"type": "session.update", "session": {
                "model": "breeze/tts-2", "audio": {"output": {"voice": "voice:old"}},
            }})
            await _say(session, "Hello")
    finally:
        await session.close()

    messages = [e["error"]["message"] for e in session.ws.of_type("error")]
    assert any("'gone'" in m and "unavailable" in m for m in messages), messages
    assert not [r for r in router.requests if r.get("model") == "breeze/tts-2"]


@pytest.mark.asyncio
async def test_a_waiting_phrase_of_a_cloned_voice_speaks_with_its_recording_too(assistant_env):  # noqa: F811
    """A cloning model has no voice without the recording: the waiting phrases were sent without it and refused."""
    from src.realtime.server import _Speech

    router = _TextRecordingRouter()
    session = await _assistant_session(_FakeAssistant(_reply("Unused.")), router=router)
    session.voice_library = library = _Library()
    try:
        speech = _Speech("breeze/tts-2", "will_clone", 1.0, session.config.output_audio_format, "will_clone")
        assert session._phrase_audio(speech, "One moment.")
        plain = _Speech("kokoro", "af_heart", 1.0, session.config.output_audio_format, None)
        assert session._phrase_audio(plain, "One moment.")
    finally:
        await session.close()

    cloned, built_in = router.requests
    assert cloned["reference_audio"] == b"RIFF-will" and cloned["clone_transcript"] == "Hi, it's me."
    assert "reference_audio" not in built_in and "clone_transcript" not in built_in
    assert library.reads == ["will_clone"]


class _Models:
    """The model manager's part a session uses: holds, and the load of a worker's voice model."""

    def __init__(self):
        self.held: list[str] = []
        self.loads: list[tuple[str, dict]] = []
        self.ahead: list[str] = []

    def hold(self, model):
        self.held.append(model)
        return lambda: self.held.remove(model)

    def load(self, model, **options):
        self.loads.append((model, options, list(self.held)))

    def load_ahead(self, model):
        self.ahead.append(model)


@pytest.mark.asyncio
async def test_a_session_holds_the_models_it_transcribes_and_speaks_with_until_it_ends(assistant_env):  # noqa: F811
    """Between two turns both models are idle: without the hold the GPU guard unloaded the voice model to bring the
    STT model in, and the reply had nothing to speak with."""
    from src.config import settings
    from src.realtime.server import RealtimeSession, _stt_model_for
    from tests.test_realtime import _RecordingWebSocket

    models = _Models()
    session = RealtimeSession(_RecordingWebSocket(), _TextRecordingRouter(), ga=True, models=models)
    await session.initialize()
    stt = _stt_model_for(session.config)
    assert sorted(models.held) == sorted([stt, settings.tts_model])
    await session.handle_event({"type": "session.update", "session": {"model": "breeze/tts-2"}})
    assert sorted(models.held) == sorted([stt, "breeze/tts-2"]), "the voice model it left is released"
    await session.handle_event({"type": "session.update", "session": {"model": "breeze/tts-2"}})
    assert models.held.count("breeze/tts-2") == 1
    session.release_models()
    assert models.held == []
    session.release_models()   # ending twice is harmless
    await session.close()


@pytest.mark.asyncio
async def test_a_session_that_only_transcribes_holds_no_voice_model(assistant_env):  # noqa: F811
    from src.realtime.server import RealtimeSession, _stt_model_for
    from tests.test_realtime import _RecordingWebSocket

    models = _Models()
    session = RealtimeSession(_RecordingWebSocket(), _TextRecordingRouter(), ga=True, models=models)
    session.config.type = "transcription"
    await session.initialize()
    assert models.held == [_stt_model_for(session.config)]
    session.release_models()
    await session.close()


@pytest.mark.asyncio
async def test_a_reply_loads_a_workers_voice_model_that_is_not_loaded_before_it_speaks(assistant_env):  # noqa: F811
    """A worker's model loads only when asked. One unloaded since the session began (Models, OS_MODEL_TTL, another
    load) made every reply fail with "Model breeze/tts-2 is not loaded"."""
    from src.realtime.server import RealtimeSession, _stt_model_for
    from src.tts.external import ExternalTTSBackend
    from tests.test_realtime import _RecordingWebSocket

    class Worker(ExternalTTSBackend):
        def __init__(self):
            self.loaded = False

        def is_model_loaded(self, _model):
            return self.loaded

    class Router(_TextRecordingRouter):
        def __init__(self):
            super().__init__()
            self.worker = Worker()

        def get_backend(self, model):
            return self.worker if model.startswith("breeze/") else object()

    models, router = _Models(), Router()
    session = RealtimeSession(_RecordingWebSocket(), router, ga=True, models=models)
    session.config.model = "breeze/tts-2"
    session._hold_models()
    stt = _stt_model_for(session.config)
    assert session._ready_voice_model("breeze/tts-2") is True
    # Its own STT model is let go of for the load, so it can make room, and held again after.
    assert models.loads == [("breeze/tts-2", {"user": True, "conversation": True}, ["breeze/tts-2"])]
    assert sorted(models.held) == sorted([stt, "breeze/tts-2"])
    router.worker.loaded = True
    assert session._ready_voice_model("breeze/tts-2") is False
    assert len(models.loads) == 1, "a loaded one is left alone"
    session._ready_voice_model("kokoro")   # a reply that names its own model
    assert len(models.loads) == 1, "an in-process model loads on its first synthesis"
    assert sorted(models.held) == sorted([stt, "breeze/tts-2", "kokoro"]), "held next to the session's voice model"
    session.release_models()
    await session.close()


class _UnloadedWorkerRouter(_TextRecordingRouter):
    """A router whose Breeze model is a worker's and isn't loaded."""

    def __init__(self):
        super().__init__()
        from src.tts.external import ExternalTTSBackend

        class Worker(ExternalTTSBackend):
            def __init__(self):
                pass

            def is_model_loaded(self, _model):
                return False

        self.worker = Worker()

    def get_backend(self, model):
        return self.worker if model.startswith("breeze/") else object()


@pytest.mark.asyncio
async def test_a_reply_whose_voice_model_cannot_load_says_why_and_the_stt_model_is_held_again(assistant_env):  # noqa: F811
    """The guard's refusal reached the client as an empty message: Talk showed "Couldn't speak the answer." alone."""
    from src.model_manager import ModelLifecycleError
    from src.realtime.server import RealtimeSession, _stt_model_for
    from tests.test_realtime import _RecordingWebSocket

    class Refusing(_Models):
        def load(self, model, **options):
            super().load(model, **options)
            raise ModelLifecycleError(
                message="Not enough GPU memory to load breeze/tts-2: unload nvidia/parakeet first.",
                code="insufficient_gpu_memory", model_id=model, status_code=503,
            )

    models, websocket = Refusing(), _RecordingWebSocket()
    session = RealtimeSession(websocket, _UnloadedWorkerRouter(), ga=True, models=models)
    session.config.model = "breeze/tts-2"
    session._hold_models()
    await session._handle_response_create({"response": {"instructions": "Hello"}})

    error = websocket.of_type("error")[0]["error"]
    assert error["code"] == "tts_error"
    assert models.ahead == [], "nothing was loaded, so the STT model wasn't asked for again"
    assert error["message"] == "Not enough GPU memory to load breeze/tts-2: unload nvidia/parakeet first."
    assert websocket.of_type("response.done")[0]["response"]["status"] == "failed"
    assert sorted(models.held) == sorted([_stt_model_for(session.config), "breeze/tts-2"])
    session.release_models()
    await session.close()


@pytest.mark.asyncio
async def test_the_stt_model_starts_loading_when_the_client_sets_the_session_up_not_at_the_first_turn(assistant_env):  # noqa: F811
    """The first turn of a conversation waited 10 to 20 s for the STT model to load before it was transcribed."""
    from src.realtime.server import RealtimeSession, _stt_model_for
    from tests.test_realtime import _RecordingWebSocket

    models = _Models()
    session = RealtimeSession(_RecordingWebSocket(), _TextRecordingRouter(), ga=True, models=models)
    await session.initialize()
    assert models.ahead == [], "not before the client has named its models: the voice model isn't held yet"
    await session.handle_event({"type": "session.update", "session": {"model": "breeze/tts-2"}})
    await session._stt_ahead[1]
    stt = _stt_model_for(session.config)
    assert models.ahead == [stt]
    assert "breeze/tts-2" in models.held, "held first, so the STT load can't unload it"
    await session.handle_event({"type": "session.update", "session": {"instructions": "Be brief."}})
    assert models.ahead == [stt], "once per model"

    def failing(_model):
        raise RuntimeError("no room")

    models.load_ahead = failing
    session._stt_ahead = None
    await session.handle_event({"type": "session.update", "session": {"instructions": "Be brief."}})
    await session._stt_ahead[1]   # a load that fails is the first turn's to report
    session.release_models()
    await session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("via", ["query", "session.update"])
async def test_a_model_a_turn_would_refuse_is_not_loaded_ahead(assistant_env, via):  # noqa: F811
    """A legacy session names its STT model itself. One the server doesn't offer is refused at the turn; loading
    ahead fetched and loaded it."""
    from src.config import settings
    from src.realtime.server import RealtimeSession, stt_router
    from src.services.stt import UnknownModelError, check_stt_model_offered
    from tests.test_realtime import _RecordingWebSocket

    unknown = "someone/any-hf-repo"
    with pytest.raises(UnknownModelError):
        check_stt_model_offered(unknown, stt_router, settings)
    models = _Models()
    session = RealtimeSession(_RecordingWebSocket(), _TextRecordingRouter(), ga=False, models=models,
                              model=unknown if via == "query" else "")
    session.config.turn_detection = None
    update = {"instructions": "hi"} if via == "query" else {"model": unknown}
    await session.handle_event({"type": "session.update", "session": update})
    assert session._stt_ahead is None and models.ahead == []
    session.release_models()
    await session.close()


@pytest.mark.asyncio
async def test_a_session_with_transcription_off_loads_no_stt_model_ahead(assistant_env):  # noqa: F811
    from src.realtime.server import RealtimeSession
    from tests.test_realtime import _RecordingWebSocket

    models = _Models()
    session = RealtimeSession(_RecordingWebSocket(), _TextRecordingRouter(), ga=True, models=models)
    session.config.input_audio_transcription = None
    session._load_stt_ahead()
    assert session._stt_ahead is None and models.ahead == []
    session.release_models()
    await session.close()


@pytest.mark.asyncio
async def test_a_session_that_ends_while_a_reply_loads_its_voice_model_leaves_no_hold_behind(assistant_env):  # noqa: F811
    """The load runs in a thread that held the STT model again when it finished, after the session had let go of
    everything: the model could never make room again until a restart."""
    import threading

    from src.realtime.server import RealtimeSession
    from tests.test_realtime import _RecordingWebSocket

    entered, finish = threading.Event(), threading.Event()

    class Slow(_Models):
        def load(self, model, **options):
            super().load(model, **options)
            entered.set()
            assert finish.wait(10)

    models = Slow()
    session = RealtimeSession(_RecordingWebSocket(), _UnloadedWorkerRouter(), ga=True, models=models)
    session.config.model = "breeze/tts-2"
    session._hold_models()
    loading = asyncio.create_task(asyncio.to_thread(session._ready_voice_model, "breeze/tts-2"))
    await asyncio.to_thread(entered.wait, 10)
    await session.handle_event({"type": "session.update", "session": {"instructions": "hi"}})
    assert models.held == ["breeze/tts-2"], "the STT model stays let go of while the load runs"
    session.release_models()   # the client left
    assert models.held == []
    finish.set()
    await loading
    assert models.held == [], "nothing is held after the session ended"
    await session.close()


@pytest.mark.asyncio
async def test_the_realtime_route_gives_a_session_the_model_manager_and_lets_go_of_its_models_when_it_ends():
    """The wiring: without it no session holds anything, and nothing above notices."""
    import json

    from starlette.websockets import WebSocket

    from src.realtime import server
    from tests.test_realtime import _scripted_vad

    models, sent, seen = _Models(), [], {}
    incoming = [{"type": "websocket.connect"},
                {"type": "websocket.receive", "text": json.dumps({"type": "input_audio_buffer.clear"})}]
    cleared = asyncio.Event()

    async def receive():
        if incoming:
            return incoming.pop(0)
        await cleared.wait()
        seen["held"] = list(models.held)
        return {"type": "websocket.disconnect", "code": 1000}

    async def send(message):
        sent.append(message)
        if "input_audio_buffer.cleared" in message.get("text", ""):
            cleared.set()

    scope = {"type": "websocket", "path": "/v1/realtime", "headers": [], "subprotocols": ["realtime"], "query_string": b""}
    get_vad, silero = _scripted_vad([])
    with get_vad, silero:
        await asyncio.wait_for(
            server.realtime_endpoint(WebSocket(scope, receive, send), tts_router=_TextRecordingRouter(), models=models),
            timeout=5,
        )
    assert len(seen["held"]) == 2, "its STT model and its voice model, while it is open"
    assert models.held == []


def test_the_app_gives_the_realtime_route_its_model_manager():
    import inspect

    from src import main
    from src.routes import realtime

    assert "get_model_manager=lambda: model_manager" in inspect.getsource(main)
    assert "models=get_model_manager()" in inspect.getsource(realtime.create_router)
