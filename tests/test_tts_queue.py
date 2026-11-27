"""Speech requests waiting for one provider: bounded by TTS_MAX_QUEUED, and dropped when their client leaves."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from unittest.mock import patch

import numpy as np
import pytest

from src.tts.backends.base import VoiceInfo
from src.tts.router import TTSRouter


class GatedBackend:
    """A provider whose synthesis waits for ``gate``, recording each text it starts."""

    name = "fake"
    sample_rate = 24000
    capabilities = {"speed_control": True, "voice_blend": False}

    def __init__(self, gate: threading.Event) -> None:
        self.gate = gate
        self.started: list[str] = []

    def load_model(self, model_id): pass
    def unload_model(self, model_id): pass
    def is_model_loaded(self, model_id): return True
    def loaded_models(self): return []
    def list_voices(self): return [VoiceInfo(id="v", name="V")]

    def synthesize(self, text, voice, speed=1.0, lang_code=None, **options):
        self.started.append(text)
        self.gate.wait(30)
        yield np.full(2400, 0.25, dtype=np.float32)


@contextlib.contextmanager
def _app(backend, **overrides):
    from src import main as main_module

    with patch("src.tts.router._discover_backends", return_value={}):
        router = TTSRouter(device="cpu", external_providers="")
    router.register_backend("fake", backend)
    overrides.setdefault("tts_cache_enabled", False)
    overrides.setdefault("tts_trim_silence", False)
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(main_module, "tts_router", router))
        for name, value in overrides.items():
            stack.enter_context(patch.object(main_module.settings, name, value))
        yield main_module.app


async def _post(app, payload, *, leave_after_s=None, path="/v1/audio/speech"):
    """POST through the ASGI app; the client disconnects after ``leave_after_s`` (never with None). Returns the status."""
    body = json.dumps(payload).encode()
    sent, gone = False, asyncio.Event()
    if leave_after_s is not None:
        asyncio.get_running_loop().call_later(leave_after_s, gone.set)
    status: list[int] = []

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            status.append(message["status"])
        if message["type"] == "http.response.body" and not message.get("more_body"):
            gone.set()  # the response is complete: the server sees the disconnect from here on

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
        "path": path, "raw_path": path.encode(), "root_path": "", "scheme": "http",
        "query_string": b"", "client": ("testclient", 50000), "server": ("testserver", 80), "extensions": {},
        "headers": [(b"host", b"testserver"), (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode())],
    }
    await app(scope, receive, send)
    return status[0] if status else None


def _speech(text):
    return {"model": "fake", "input": text, "voice": "v", "response_format": "pcm"}


async def test_a_queued_request_whose_client_left_is_not_synthesised():
    gate = threading.Event()
    backend = GatedBackend(gate)
    with _app(backend) as app:
        tasks = [asyncio.create_task(_post(app, _speech(f"request {i}"), leave_after_s=0.3)) for i in range(5)]
        try:
            await asyncio.sleep(1.0)  # every client has gone; the first request holds the provider
            assert backend.started == ["request 0"]
        finally:
            gate.set()
            await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 30)
        await asyncio.sleep(0.3)
    assert len(backend.started) == 1, f"{len(backend.started)} of 5 abandoned requests were synthesised"


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
async def test_requests_past_tts_max_queued_get_429_with_retry_after(stream):
    gate = threading.Event()
    backend = GatedBackend(gate)
    payload = {**_speech("held"), "stream_format": "audio"} if stream else _speech("held")
    with _app(backend, tts_max_queued=2) as app:
        held = [asyncio.create_task(_post(app, payload)) for _ in range(2)]
        await asyncio.sleep(0.5)
        try:
            from fastapi.testclient import TestClient

            response = await asyncio.to_thread(lambda: TestClient(app).post("/v1/audio/speech", json=payload))
            assert response.status_code == 429
            assert response.json()["error"]["code"] == "tts_queue_full"
            assert response.headers["Retry-After"] == "5"
        finally:
            gate.set()
            statuses = await asyncio.wait_for(asyncio.gather(*held), 30)
    assert statuses == [200, 200]


async def test_a_stream_whose_client_left_before_its_first_audio_is_answered_499_and_never_synthesised():
    gate = threading.Event()
    backend = GatedBackend(gate)
    stream = {**_speech("streamed"), "stream_format": "audio"}
    with _app(backend, tts_max_queued=2) as app:
        first = asyncio.create_task(_post(app, _speech("holding the provider")))
        await asyncio.sleep(0.3)
        left = asyncio.create_task(_post(app, stream, leave_after_s=0.3))
        try:
            assert await asyncio.wait_for(left, 10) == 499
        finally:
            gate.set()
            await asyncio.wait_for(first, 30)
        await asyncio.sleep(0.5)  # the stream's worker takes the provider lock, sees the cancel and ends
        assert backend.started == ["holding the provider"]
        assert await asyncio.wait_for(_post(app, _speech("next")), 10) == 200  # its queue place came back
