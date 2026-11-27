"""/v1/audio/stream's decode schedule: one interim decode at a time, of the newest audio; work stops when the client
has gone; one frame holds at most MAX_FRAME_SECONDS of audio."""

from __future__ import annotations

import asyncio
import io
import json
import threading
import time
import wave

import numpy as np

import src.streaming as streaming
from src.streaming import MAX_FRAME_SECONDS, StreamingSession

RATE = 16000


def _pcm(seconds: float) -> bytes:
    return np.full(int(RATE * seconds), 1, dtype="<i2").tobytes()


class _WS:
    def __init__(self, messages, pace: float = 0.0):
        self._messages = list(messages)
        self._pace = pace
        self.sent: list[dict] = []
        self.scope = {"type": "websocket", "subprotocols": []}

    async def accept(self, subprotocol=None):
        pass

    async def close(self, code: int, reason: str):
        self.closed = (code, reason)

    async def receive(self):
        if self._pace:
            await asyncio.sleep(self._pace)
        if self._messages:
            return self._messages.pop(0)
        return {"type": "websocket.disconnect"}

    async def send_text(self, text: str):
        self.sent.append(json.loads(text))


class _Model:
    """Takes ``delay`` s per decode and records the seconds of audio each decode was given."""

    def __init__(self, delay: float = 0.0, gate: threading.Event | None = None):
        self.delay, self.gate = delay, gate
        self.decoded: list[float] = []

    def is_model_loaded(self, _model):
        return True

    def load_model(self, _model):
        return None

    def transcribe(self, *, audio, **_kwargs):
        with wave.open(io.BytesIO(audio), "rb") as wav:
            self.decoded.append(wav.getnframes() / wav.getframerate())
        if self.gate is not None:
            self.gate.wait(10)
        time.sleep(self.delay)
        return {"text": "hello world"}


def _session(ws) -> StreamingSession:
    return StreamingSession(ws=ws, model="m", language=None, sample_rate=RATE, interim_results=True,
                            endpointing_ms=300, vad_enabled=False)


def _audio(data: bytes) -> dict:
    return {"type": "websocket.receive", "bytes": data}


STOP = {"type": "websocket.receive", "text": '{"type":"stop"}'}


async def test_a_backlog_of_frames_is_decoded_a_few_times_not_once_per_frame(monkeypatch):
    model = _Model(delay=0.05)
    monkeypatch.setattr(streaming, "backend_router", model)
    ws = _WS([_audio(_pcm(0.1)) for _ in range(30)] + [STOP])  # 3 s already waiting

    await _session(ws).run()

    assert len(model.decoded) <= 3, model.decoded  # interims skipped while behind, then the final
    assert model.decoded[-1] == 3.0  # the final has all of it


async def test_one_large_frame_under_the_cap_orders_a_bounded_number_of_decodes(monkeypatch):
    model = _Model()
    monkeypatch.setattr(streaming, "backend_router", model)
    ws = _WS([_audio(_pcm(MAX_FRAME_SECONDS - 0.5))])

    await _session(ws).run()

    assert len(model.decoded) <= 3, model.decoded


async def test_a_slow_model_gets_the_newest_audio_each_pass(monkeypatch):
    model = _Model(delay=0.25)
    monkeypatch.setattr(streaming, "backend_router", model)
    ws = _WS([_audio(_pcm(0.1)) for _ in range(20)] + [STOP], pace=0.05)  # live, 2 s, faster than the model

    await _session(ws).run()

    interims = model.decoded[:-1]
    assert len(interims) < 10, interims  # far fewer than the 20 frames
    assert all(later > earlier for earlier, later in zip(interims, interims[1:]))  # each pass took newer audio


async def test_a_frame_over_the_cap_is_refused_with_1009_and_nothing_is_decoded(monkeypatch):
    model = _Model()
    monkeypatch.setattr(streaming, "backend_router", model)
    ws = _WS([_audio(_pcm(MAX_FRAME_SECONDS + 1))])

    ending = await _session(ws).run()

    assert ending == (1009, "Audio frame too large")
    assert model.decoded == []
    assert any(e["type"] == "error" and "smaller frames" in e["message"] for e in ws.sent)


async def test_decoding_stops_once_sends_to_the_client_fail(monkeypatch):
    model = _Model()
    monkeypatch.setattr(streaming, "backend_router", model)

    class Gone(_WS):
        async def send_text(self, text: str):
            if json.loads(text).get("type") == "transcript":
                raise RuntimeError("Cannot call send once a close message has been sent")
            await super().send_text(text)

    ws = Gone([_audio(_pcm(0.1)) for _ in range(50)], pace=0.01)

    await _session(ws).run()

    assert len(model.decoded) <= 2, model.decoded  # the first failed send ends the session


async def test_an_interim_decode_that_ends_after_its_utterance_is_finalized_is_dropped(monkeypatch):
    gate = threading.Event()

    class StaleFirst(_Model):
        def transcribe(self, **kwargs):
            first = not self.decoded
            super().transcribe(**kwargs)
            return {"text": "stale interim words" if first else "the final words"}

    model = StaleFirst(gate=gate)
    monkeypatch.setattr(streaming, "backend_router", model)
    session = _session(_WS([]))
    session.max_utterance_bytes = len(_pcm(0.5))

    await session._handle_audio(_pcm(0.3))  # an interim decode starts and waits in the model
    for _ in range(50):
        if model.decoded:
            break
        await asyncio.sleep(0.01)
    gate.set()
    await session._handle_audio(_pcm(0.3))  # the utterance reaches its cap: finalized
    await session._stop_interim()

    transcripts = [e for e in session.ws.sent if e["type"] == "transcript"]
    assert transcripts and transcripts[-1]["speech_final"] and transcripts[-1]["text"] == "the final words"
    assert not any("stale" in e["text"] for e in transcripts), transcripts  # the slow interim was dropped


async def test_a_failure_in_the_interim_task_ends_the_stream_with_1011(monkeypatch):
    monkeypatch.setattr(streaming, "backend_router", _Model())

    def broken(_text):
        raise RuntimeError("agreement broke")

    ws = _WS([_audio(_pcm(0.1)) for _ in range(10)], pace=0.02)
    session = _session(ws)
    monkeypatch.setattr(session.agreement, "process", broken)

    assert await session.run() == (1011, "Streaming session failed")
    assert ws.sent[-1]["type"] == "session.end"


async def test_the_stop_flush_starts_no_interim_decode_beside_the_final(monkeypatch):
    model = _Model(delay=0.05)
    monkeypatch.setattr(streaming, "backend_router", model)
    ws = _WS([_audio(_pcm(0.1)) for _ in range(3)] + [_audio(_pcm(0.05)), STOP], pace=0.1)  # a part chunk at the end
    session = _session(ws)

    await session.run()

    assert model.decoded.count(model.decoded[-1]) == 1, model.decoded  # the final, once
    assert session._interim_task is None


async def test_a_stream_that_sends_nothing_is_closed_after_the_idle_timeout(monkeypatch):
    monkeypatch.setattr(streaming, "backend_router", _Model())
    monkeypatch.setattr(streaming.settings, "os_stream_idle_timeout_s", 1)

    class Silent(_WS):
        async def receive(self):
            await asyncio.Event().wait()  # an open socket that never sends

    ws = Silent([])
    ending = await asyncio.wait_for(_session(ws).run(), timeout=10)

    assert ending == (4008, "Stream idle timeout")
    assert any(e["type"] == "error" and "OS_STREAM_IDLE_TIMEOUT_S" in e["message"] for e in ws.sent)
    assert ws.sent[-1] == {**ws.sent[-1], "type": "session.end", "reason": "idle_timeout"}
