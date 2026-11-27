"""The GPU memory guard (src/gpu_memory.py): every load onto the GPU is checked against the card's free memory.

The card, the core backends and the workers are fakes: a FakeCard is the guard's probe, and each fake model takes its
size from it when it loads and gives it back when it unloads. The workers are real ExternalTTSBackends talking to a
fake worker's HTTP endpoints. No GPU is needed.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import io
import json
import threading
import time
import urllib.error
import urllib.parse
from unittest.mock import patch

import numpy as np
import pytest

from src.config import settings
from src.gpu_memory import (
    BIG_MODEL_MB,
    LOCKED,
    GpuMemory,
    GpuMemoryGuard,
    GpuMemoryProbe,
    GpuResident,
    InsufficientGpuMemoryError,
    max_big_models,
)
from src.model_manager import ModelLifecycleError, ModelManager
from src.model_registry import get_known_model
from src.models import LoadedModelInfo
from src.router import BackendRouter
from src.tts.backends.base import TTSLoadedModelInfo, TTSModelManifest
from src.tts.router import TTSRouter

PARAKEET = "nvidia/parakeet-tdt-0.6b-v2"
WHISPER_SMALL = "Systran/faster-whisper-small"
WHISPER_MEDIUM = "Systran/faster-whisper-medium"
WHISPER_TURBO = "deepdml/faster-whisper-large-v3-turbo-ct2"
QWEN3 = "qwen3/0.6b-custom-voice"
CHATTERBOX_REGULAR = "chatterbox/regular"
CHATTERBOX_TURBO = "chatterbox/turbo"
FISH = "fish/s2-pro"
BREEZE = "breeze/tts-2"
GB8, GB16, GB24 = 8192, 16384, 24576
REAL_GROWTH_MB = ModelManager.__dict__["_growth_mb"]
REAL_MAY_DISPLACE = ModelManager.__dict__["_may_displace_stt"]


def gpu_mb(model_id: str) -> int:
    return get_known_model(model_id)["gpu_mb"]


class FakeCard:
    """The GPU: what each model and other program holds on it. It is the guard's probe."""

    def __init__(self, total_mb: int, other_mb: int = 400) -> None:
        self.total_mb = total_mb
        self.held: dict[str, int] = {"other programs": other_mb}
        # Memory an unloaded worker model still holds until its process ends: key -> reads left.
        self._releasing: dict[str, int] = {}
        self.reads = 0

    def read(self) -> GpuMemory:
        self.reads += 1
        for key in list(self._releasing):
            self._releasing[key] -= 1
            if self._releasing[key] <= 0:
                del self._releasing[key]
                self.held.pop(key, None)
        return GpuMemory(free_mb=self.total_mb - sum(self.held.values()), total_mb=self.total_mb)

    def take(self, key: str, mb: int) -> None:
        self.held[key] = mb

    def give_back(self, key: str, *, after_reads: int = 0) -> None:
        if after_reads:
            self._releasing[key] = after_reads
        else:
            self.held.pop(key, None)


class FakeSttBackend:
    """A core STT backend on the GPU (faster-whisper or Parakeet): it loads a model on its first decode."""

    def __init__(self, name: str, card: FakeCard) -> None:
        self.name = name
        self.card = card
        self.loaded: dict[str, float] = {}
        self.busy: set[str] = set()
        self.loads: list[str] = []

    def load_model(self, model_id: str, _model_path: str | None = None) -> None:
        if model_id not in self.loaded:
            self.card.take(model_id, gpu_mb(model_id))
            self.loaded[model_id] = time.time()
            self.loads.append(model_id)

    def unload_model(self, model_id: str) -> None:
        self.loaded.pop(model_id, None)
        self.card.give_back(model_id)

    def unload_if_idle(self, model_id: str) -> bool:
        if model_id in self.busy:
            return False
        self.unload_model(model_id)
        return True

    def is_model_loaded(self, model_id: str) -> bool:
        return model_id in self.loaded

    def loaded_models(self) -> list[LoadedModelInfo]:
        return [LoadedModelInfo(model=m, backend=self.name, device="cuda", compute_type="float16", loaded_at=t,
                                last_used_at=t) for m, t in self.loaded.items()]

    def list_cached_models(self) -> list:
        return []

    def transcribe(self, audio: bytes, model: str, **_kwargs) -> dict:
        self.load_model(model)  # as faster-whisper does on a first use
        return {"text": "ok"}


class FakeKokoro:
    """Kokoro on the GPU: it loads on its first synthesis."""

    name = "kokoro"
    sample_rate = 24000
    capabilities: dict = {}

    def __init__(self, card: FakeCard, device: str = "cuda") -> None:
        self.card = card
        self.device = device
        self.loaded_at: float | None = None

    def _get_device(self) -> str:
        return self.device

    def load_model(self, model_id: str = "kokoro") -> None:
        if self.loaded_at is None:
            self.card.take("kokoro", gpu_mb("kokoro"))
            self.loaded_at = time.time()

    def unload_model(self, model_id: str = "kokoro") -> None:
        self.loaded_at = None
        self.card.give_back("kokoro")

    def is_model_loaded(self, model_id: str) -> bool:
        return self.loaded_at is not None

    def loaded_models(self) -> list[TTSLoadedModelInfo]:
        if self.loaded_at is None:
            return []
        return [TTSLoadedModelInfo(model="kokoro", backend="kokoro", device=self.device, loaded_at=self.loaded_at,
                                   last_used_at=self.loaded_at)]

    def list_voices(self) -> list:
        return []

    def synthesize(self, text, voice, speed=1.0, lang_code=None, **_kwargs):
        self.load_model()
        yield np.zeros(4, dtype=np.float32)


class _Response(io.BytesIO):
    headers: dict = {}

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


class FakeWorker:
    """A GPU worker's HTTP endpoints (worker contract v1). ``reports`` False is a worker from before the memory fields:
    no gpu_memory_mb in its manifest and no gpu_memory in its /health. ``downloads``: it has POST /v1/models/download
    (Breeze); the others answer it 404, as FastAPI does for a route it doesn't have."""

    def __init__(self, provider: str, card: FakeCard, sizes: dict[str, int], *, reports: bool = True,
                 release_after_reads: int = 0, downloads: bool = False) -> None:
        self.provider = provider
        self.card = card
        self.sizes = sizes
        self.reports = reports
        self.release_after_reads = release_after_reads
        self.downloads = downloads
        self.loaded: str | None = None
        self.loaded_at: float | None = None
        self.loads: list[str] = []
        self.unloads: list[str] = []
        self.calls: list[str] = []
        self.on_download = None

    def _manifest(self) -> dict:
        models = []
        for model_id, mb in self.sizes.items():
            model = {"id": model_id, "provider": self.provider, "sample_rate": 24000, "capabilities": {},
                     "voices": []}
            if self.reports:
                model["gpu_memory_mb"] = mb
            models.append(model)
        return {"schema_version": 1, "provider": self.provider, "models": models}

    def _health(self) -> dict:
        health = {"status": "ok", "provider": self.provider, "loaded_model": self.loaded, "device": "cuda:0",
                  "loaded_at": self.loaded_at, "last_used_at": self.loaded_at, "busy": False}
        if self.reports:
            held = self.card.held.get(self.provider) if self.loaded else None
            need = self.sizes.get(self.loaded) if self.loaded else None
            health["gpu_memory"] = {"model_mb": held, "need_mb": need}
        return health

    def _unload(self) -> None:
        if self.loaded:
            self.unloads.append(self.loaded)
            self.loaded = None
            self.card.give_back(self.provider, after_reads=self.release_after_reads)

    def open(self, request, timeout=None):
        path = urllib.parse.urlsplit(request.full_url).path
        if request.get_method() == "POST":
            self.calls.append(path)
        if path == "/v1/models/download" and not self.downloads:
            raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO(b'{"detail":"Not Found"}'))
        if path == "/v1/models/download":
            if self.on_download is not None:
                self.on_download()
            body = {"status": "downloaded", "model": json.loads(request.data)["model"]}
        elif path == "/v1/manifest":
            body = self._manifest()
        elif path == "/health":
            body = self._health()
        elif path == "/v1/models/load":
            model_id = json.loads(request.data)["model"]
            if self.loaded != model_id:
                self._unload()  # a worker holds one model
                self.card.take(self.provider, self.sizes[model_id])
                self.loaded, self.loaded_at = model_id, time.time()
                self.loads.append(model_id)
            body = {"status": "loaded", "model": model_id}
        elif path == "/v1/models/unload":
            self._unload()
            body = {"status": "unloaded"}
        else:  # pragma: no cover - the core asks nothing else here
            raise AssertionError(path)
        return _Response(json.dumps(body).encode())


class Server:
    """A core with Parakeet and Whisper, Kokoro, and the four GPU workers, on one fake card."""

    def __init__(self, card: FakeCard, *, workers_report: bool = True, release_after_reads: int = 0) -> None:
        self.card = card
        self.stt = BackendRouter()
        self.whisper = FakeSttBackend("faster-whisper", card)
        self.parakeet = FakeSttBackend("parakeet", card)
        self.stt._backends = {"faster-whisper": self.whisper, "parakeet": self.parakeet}
        self.stt._default_backend = self.whisper
        self.workers = {
            "qwen3": FakeWorker("qwen3", card, {QWEN3: 3500}, reports=workers_report,
                                release_after_reads=release_after_reads),
            "chatterbox": FakeWorker("chatterbox", card, {CHATTERBOX_REGULAR: 3000, CHATTERBOX_TURBO: 2500},
                                     reports=workers_report, release_after_reads=release_after_reads),
            "fish": FakeWorker("fish", card, {FISH: 3300}, reports=workers_report,
                               release_after_reads=release_after_reads),
            "breeze": FakeWorker("breeze", card, {BREEZE: 4450}, reports=workers_report,
                                 release_after_reads=release_after_reads, downloads=True),
        }
        urls = {name: f"http://{name}.test:8200" for name in self.workers}
        with patch("src.tts.router._discover_backends", return_value={}):
            self.tts = TTSRouter(device="cuda", external_providers=json.dumps(urls))
        self.kokoro = FakeKokoro(card)
        self.tts.register_backend("kokoro", self.kokoro)
        for name, worker in self.workers.items():
            self.tts._backends[name]._opener.open = worker.open
        self.manager = ModelManager(self.stt, self.tts)
        self.sleeps: list[float] = []
        self.manager.gpu_guard = GpuMemoryGuard(card, sleep=self.sleeps.append)

    def start_pinned_pair(self) -> None:
        """Parakeet and Kokoro, loaded at startup."""
        self.parakeet.load_model(PARAKEET)
        self.kokoro.load_model()

    def loaded(self) -> set[str]:
        return {m.id for m in self.manager.list_loaded()}


@pytest.fixture(autouse=True)
def guard_settings(monkeypatch):
    monkeypatch.setattr(settings, "os_gpu_memory_guard", True)
    monkeypatch.setattr(settings, "os_gpu_headroom_mb", 600)
    monkeypatch.setattr(settings, "os_gpu_max_big_models", "auto")
    monkeypatch.setattr(settings, "os_pin_default_models", True)
    monkeypatch.setattr(settings, "stt_model", PARAKEET)
    monkeypatch.setattr(settings, "tts_model", "kokoro")
    monkeypatch.setattr(settings, "tts_enabled", True)
    monkeypatch.setattr(settings, "stt_device", "cuda")
    monkeypatch.setattr(settings, "tts_device", "cuda")
    monkeypatch.setattr(settings, "stt_parakeet_gpu_mem_limit_mb", 2304)
    # The pinned models' growth has its own tests; the others count only what is loaded.
    monkeypatch.setattr(ModelManager, "_growth_mb", staticmethod(lambda model_id, gpu_mb: 0))
    # So is unloading the pinned STT model for an explicit load.
    monkeypatch.setattr(ModelManager, "_may_displace_stt", lambda self, model_id, model_type: False)


def _since(server: Server, model_id: str, seconds_ago: float) -> None:
    """Mark a loaded core STT model as last used this long ago."""
    backend = server.parakeet if model_id == PARAKEET else server.whisper
    backend.loaded[model_id] = time.time() - seconds_ago


# ── Fits, makes room, or refuses ─────────────────────────────────────────────────────────────────────────────────


def test_a_model_that_fits_loads_and_nothing_is_unloaded():
    server = Server(FakeCard(GB8))
    server.start_pinned_pair()

    server.manager.load(QWEN3, keep_pinned=True)

    assert server.loaded() == {PARAKEET, "kokoro", QWEN3}
    assert server.workers["qwen3"].loads == [QWEN3]
    assert server.card.reads > 0, "the guard read the card before the load"


def test_a_model_that_does_not_fit_unloads_the_least_recently_used_idle_model_first(monkeypatch):
    monkeypatch.setattr(settings, "os_gpu_max_big_models", "0")  # free memory only
    server = Server(FakeCard(GB8))
    server.start_pinned_pair()
    server.whisper.load_model(WHISPER_MEDIUM)  # 2000 MiB, used an hour ago
    server.whisper.load_model(WHISPER_SMALL)  # 900 MiB, used a minute ago
    _since(server, WHISPER_MEDIUM, 3600)
    _since(server, WHISPER_SMALL, 60)
    _since(server, PARAKEET, 7200)  # the oldest, but pinned
    # 8192 - 400 - 1500 - 1230 - 2000 - 900 = 2162 MiB free; Chatterbox Turbo needs 2500 + 600.

    server.manager.load(CHATTERBOX_TURBO, keep_pinned=True)

    assert server.loaded() == {PARAKEET, "kokoro", WHISPER_SMALL, CHATTERBOX_TURBO}
    assert WHISPER_MEDIUM not in server.whisper.loaded


def test_a_model_that_cannot_fit_is_refused_naming_the_need_what_is_free_and_the_pinned_pair_stays():
    card = FakeCard(GB8, other_mb=3000)  # a game holds 2.6 GB besides the desktop
    server = Server(card)
    server.start_pinned_pair()
    # 8192 - 3000 - 1500 - 1230 = 2462 MiB free; Qwen3 needs 3500 + 600.

    with pytest.raises(ModelLifecycleError) as caught:
        server.manager.load(QWEN3, keep_pinned=True)

    error = caught.value
    assert (error.code, error.status_code) == ("insufficient_gpu_memory", 503)
    assert error.message.startswith(
        f"Not enough GPU memory to load {QWEN3}: it needs about 3.4 GiB plus 600 MiB of headroom, and 2.4 GiB of the "
        "card's 8.0 GiB is free."
    ), error.message
    assert f"The pinned defaults ({PARAKEET}, kokoro) stay loaded" in error.message
    assert error.details["gpu"] | {"unloadable": None} == {
        "model": QWEN3, "need_mb": 3500, "headroom_mb": 600, "growth_mb": 0, "free_mb": 2462, "total_mb": GB8,
        "unloadable": None,
    }
    assert server.loaded() == {PARAKEET, "kokoro"}
    assert server.workers["qwen3"].loads == [], "the worker was never asked to load"


def test_nothing_is_unloaded_when_unloading_every_idle_model_would_still_not_make_room(monkeypatch):
    monkeypatch.setattr(settings, "os_gpu_max_big_models", "0")
    server = Server(FakeCard(GB8, other_mb=3000))
    server.start_pinned_pair()
    server.whisper.load_model(WHISPER_SMALL)
    # 8192 - 3000 - 1500 - 1230 - 900 = 1562 MiB free, 2462 with Whisper small unloaded; Qwen3 needs 4100.

    with pytest.raises(ModelLifecycleError) as caught:
        server.manager.load(QWEN3, keep_pinned=True)

    assert f"Even with {WHISPER_SMALL} (0.9 GiB) unloaded it wouldn't fit: close other programs" in caught.value.message
    assert server.loaded() == {PARAKEET, "kokoro", WHISPER_SMALL}


def test_a_busy_model_is_not_unloaded_and_the_refusal_says_it_is_busy(monkeypatch):
    monkeypatch.setattr(settings, "os_gpu_max_big_models", "0")
    server = Server(FakeCard(GB8, other_mb=1300))
    server.start_pinned_pair()
    server.whisper.load_model(WHISPER_MEDIUM)
    server.whisper.busy.add(WHISPER_MEDIUM)  # transcribing a long file
    # 8192 - 1300 - 1500 - 1230 - 2000 = 2162 MiB free: unloading Whisper medium would make room (4162 for 4100), but
    # it is busy.

    with pytest.raises(ModelLifecycleError) as caught:
        server.manager.load(QWEN3, keep_pinned=True)

    assert caught.value.code == "insufficient_gpu_memory"
    assert f"Unload a model you aren't using ({WHISPER_MEDIUM} (2.0 GiB, busy))" in caught.value.message
    assert caught.value.details["gpu"]["unloadable"] == [{"model": WHISPER_MEDIUM, "gpu_mb": 2000, "busy": True}]
    assert server.loaded() == {PARAKEET, "kokoro", WHISPER_MEDIUM}


def test_the_refusal_reaches_the_models_view_as_a_503_with_the_message_and_the_figures():
    from src.services.models import _model_http_error

    server = Server(FakeCard(GB8, other_mb=3000))
    server.start_pinned_pair()
    with pytest.raises(ModelLifecycleError) as caught:
        server.manager.load(QWEN3, keep_pinned=True)

    http = _model_http_error(caught.value)

    assert http.status_code == 503
    assert http.detail["code"] == "insufficient_gpu_memory"
    assert http.detail["message"] == caught.value.message
    assert http.detail["gpu"]["need_mb"] == 3500


def test_an_unload_a_worker_finishes_later_is_waited_for_before_the_load():
    # Chatterbox and Fish give an unloaded model's memory back when their process restarts, seconds later.
    server = Server(FakeCard(GB8), release_after_reads=12)
    server.start_pinned_pair()
    server.manager.load(FISH, keep_pinned=True)  # 3300 MiB; 1762 MiB left

    server.manager.load(QWEN3, keep_pinned=True)

    assert server.workers["fish"].unloads == [FISH]
    assert server.loaded() == {PARAKEET, "kokoro", QWEN3}
    assert server.sleeps, "the guard waited for the worker to give the memory back"


def test_switching_a_workers_model_counts_the_model_it_replaces_as_free(monkeypatch):
    monkeypatch.setattr(settings, "os_gpu_max_big_models", "0")
    server = Server(FakeCard(GB8))
    server.start_pinned_pair()
    server.whisper.load_model(WHISPER_SMALL)
    server.manager.load(CHATTERBOX_REGULAR, keep_pinned=True)
    # 8192 - 400 - 1500 - 1230 - 900 - 3000 = 1162 MiB free; Turbo needs 3100, and replaces regular's 3000. The
    # router's load is what a load that unloads nothing first (a download by loading) runs.

    server.tts.load_model(CHATTERBOX_TURBO)

    assert server.loaded() == {PARAKEET, "kokoro", WHISPER_SMALL, CHATTERBOX_TURBO}


# ── Every load path goes through it ──────────────────────────────────────────────────────────────────────────────


def test_a_transcription_that_loads_its_model_on_first_use_is_checked_first(monkeypatch):
    monkeypatch.setattr(settings, "os_gpu_max_big_models", "0")
    server = Server(FakeCard(GB8, other_mb=2700))
    server.start_pinned_pair()
    # 8192 - 2700 - 1500 - 1230 = 2762 MiB free; Whisper turbo needs 2100 + 600 = 2700: fits.
    assert server.stt.transcribe(b"audio", WHISPER_TURBO) == {"text": "ok"}
    assert WHISPER_TURBO in server.whisper.loaded

    server.whisper.unload_model(WHISPER_TURBO)
    server.card.take("another program", 500)
    with pytest.raises(InsufficientGpuMemoryError) as caught:
        server.stt.transcribe(b"audio", WHISPER_TURBO)
    assert WHISPER_TURBO not in server.whisper.loaded, "the decode never loaded it"
    assert WHISPER_TURBO in str(caught.value)

    from src.services.stt import _client_error

    http = _client_error(caught.value)
    assert (http.status_code, http.detail["code"]) == (503, "insufficient_gpu_memory")
    assert http.detail["message"] == str(caught.value)


def test_a_speech_request_that_loads_kokoro_on_first_use_is_checked_first(monkeypatch):
    monkeypatch.setattr(settings, "tts_model", "piper/en_US-amy-medium")  # Kokoro isn't a pinned default here
    server = Server(FakeCard(GB8, other_mb=6000))
    server.parakeet.load_model(PARAKEET)
    # 8192 - 6000 - 1500 = 692 MiB free; Kokoro needs 1230 + 600.

    with pytest.raises(InsufficientGpuMemoryError):
        list(server.tts.synthesize(text="Hello.", model="kokoro", voice="af_heart"))
    assert server.kokoro.loaded_at is None

    server.card.give_back("other programs")
    assert len(list(server.tts.synthesize(text="Hello.", model="kokoro", voice="af_heart"))) == 1
    assert server.kokoro.loaded_at is not None


def test_a_cpu_only_server_loads_without_any_check(monkeypatch):
    class NoGpu:
        reads = 0

        def read(self):
            NoGpu.reads += 1
            return None

    server = Server(FakeCard(GB8, other_mb=GB8))  # a "full" card that no probe can see
    server.manager.gpu_guard = GpuMemoryGuard(NoGpu())
    server.start_pinned_pair()

    server.manager.load(QWEN3, keep_pinned=True)
    server.stt.transcribe(b"audio", WHISPER_TURBO)

    assert {QWEN3, WHISPER_TURBO} <= server.loaded()
    assert server.manager.gpu_admission(QWEN3, "tts") is None


def test_a_model_that_runs_on_the_cpu_is_not_checked(monkeypatch):
    server = Server(FakeCard(GB8, other_mb=GB8))  # nothing free on the GPU
    monkeypatch.setattr(settings, "stt_device", "cpu")
    server.kokoro.device = "cpu"

    assert server.manager.gpu_need_mb(WHISPER_TURBO, "stt") is None
    assert server.manager.gpu_need_mb("kokoro", "tts") is None
    assert server.manager.gpu_need_mb("piper/en_US-amy-medium", "tts") is None  # no gpu_mb: Piper is CPU-only
    assert server.manager.gpu_admission(WHISPER_TURBO, "stt") is None


def test_the_guard_turned_off_checks_nothing(monkeypatch):
    monkeypatch.setattr(settings, "os_gpu_memory_guard", False)
    server = Server(FakeCard(GB8, other_mb=GB8))
    server.manager.load(QWEN3)
    assert QWEN3 in server.loaded()
    assert server.card.reads == 0


# ── What the workers report ──────────────────────────────────────────────────────────────────────────────────────


def test_the_workers_own_figures_are_used_for_the_need_and_for_what_a_loaded_model_holds(monkeypatch):
    monkeypatch.setattr(settings, "os_gpu_max_big_models", "0")
    server = Server(FakeCard(GB8, other_mb=2200))
    server.workers["qwen3"].sizes[QWEN3] = 2600  # bfloat16 on a newer card: less than the registry's 3500
    server.workers["chatterbox"].sizes[CHATTERBOX_TURBO] = 1800
    server.start_pinned_pair()
    server.manager.load(CHATTERBOX_TURBO, keep_pinned=True)
    busy = threading.Event()
    done = threading.Event()

    def speak():  # a synthesis holds the worker's lock: it is busy
        with server.tts._synthesis_lock_for(server.tts._backends["chatterbox"], CHATTERBOX_TURBO):
            busy.set()
            done.wait(5)

    thread = threading.Thread(target=speak)
    thread.start()
    busy.wait(5)
    try:
        # 8192 - 2200 - 1500 - 1230 - 1800 = 1462 MiB free, 3262 with Turbo unloaded; Qwen3 needs 2600 + 600.
        with pytest.raises(InsufficientGpuMemoryError) as caught:
            server.tts.load_model(QWEN3)
    finally:
        done.set()
        thread.join()

    figures = caught.value.details
    assert figures["need_mb"] == 2600, "the manifest's gpu_memory_mb, not the registry's"
    assert figures["unloadable"] == [{"model": CHATTERBOX_TURBO, "gpu_mb": 1800, "busy": True}], (
        "what the worker's /health says its model holds"
    )


def test_a_worker_from_before_the_memory_fields_is_sized_from_the_registry(monkeypatch):
    monkeypatch.setattr(settings, "os_gpu_max_big_models", "0")
    server = Server(FakeCard(GB8, other_mb=1000), workers_report=False)
    server.start_pinned_pair()
    server.manager.load(FISH, keep_pinned=True)
    fish = server.tts._backends["fish"]
    assert fish.gpu_memory_need_mb(FISH) is None
    assert [m.gpu_memory_mb for m in fish.loaded_models()] == [None]
    lock = server.tts._synthesis_lock_for(fish, FISH)
    held = threading.Event()
    release = threading.Event()
    thread = threading.Thread(target=lambda: (lock.acquire(), held.set(), release.wait(5), lock.release()))
    thread.start()
    held.wait(5)
    try:
        with pytest.raises(InsufficientGpuMemoryError) as caught:
            server.tts.load_model(QWEN3)
    finally:
        release.set()
        thread.join()

    figures = caught.value.details
    assert figures["need_mb"] == gpu_mb(QWEN3) == 3500
    assert figures["unloadable"] == [{"model": FISH, "gpu_mb": gpu_mb(FISH), "busy": True}]


def test_a_manifest_reads_gpu_memory_mb_and_takes_a_missing_or_unusable_one_as_unknown():
    base = {"id": QWEN3, "provider": "qwen3", "sample_rate": 24000, "capabilities": {}}
    assert TTSModelManifest.from_dict({**base, "gpu_memory_mb": 2600}).gpu_memory_mb == 2600
    assert TTSModelManifest.from_dict({**base, "gpu_memory_mb": 2600}).to_dict()["gpu_memory_mb"] == 2600
    for value in (None, 0, -5, "2600", True, 2.5):
        manifest = TTSModelManifest.from_dict({**base, "gpu_memory_mb": value})
        assert manifest.gpu_memory_mb is None, value
        assert "gpu_memory_mb" not in manifest.to_dict()
    assert TTSModelManifest.from_dict(base).gpu_memory_mb is None


# ── Card-size defaults ───────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("total_mb", "setting", "cap"),
    [
        (7800, "auto", 1), (GB8, "auto", 1), (12288, "auto", 2), (15900, "auto", 2), (GB16, "auto", 2),
        (23600, "auto", None), (GB24, "auto", None), (49152, "auto", None),
        (GB8, "3", 3), (GB24, "1", 1), (GB8, "0", None),
    ],
)
def test_the_cap_on_big_models_comes_from_the_card_size_unless_it_is_set(monkeypatch, total_mb, setting, cap):
    monkeypatch.setattr(settings, "os_gpu_max_big_models", setting)
    assert max_big_models(total_mb) == cap


@pytest.mark.parametrize(
    ("total_mb", "unloaded"),
    [
        pytest.param(GB8, {QWEN3, FISH}, id="8-GB-one-big-model"),
        pytest.param(GB16, {QWEN3}, id="16-GB-two-big-models"),
        pytest.param(GB24, set(), id="24-GB-no-cap"),
    ],
)
def test_big_models_loaded_at_once_follow_the_card_size(total_mb, unloaded):
    server = Server(FakeCard(total_mb))
    server.start_pinned_pair()

    # 3500, 3300 and 2500 MiB, loaded in turn as requests would, each next to the models loaded before
    for model_id in (QWEN3, FISH, CHATTERBOX_TURBO):
        server.tts.load_model(model_id)
        time.sleep(0.01)

    assert server.loaded() == {PARAKEET, "kokoro", QWEN3, FISH, CHATTERBOX_TURBO} - unloaded


def test_the_cap_refuses_when_the_big_model_holding_its_place_is_busy():
    server = Server(FakeCard(GB16))
    server.start_pinned_pair()
    server.whisper.load_model(WHISPER_TURBO)  # 2100 MiB: a big model too
    server.whisper.busy.add(WHISPER_TURBO)
    server.manager.load(FISH, keep_pinned=True)
    lock = server.tts._synthesis_lock_for(server.tts._backends["fish"], FISH)
    held = threading.Event()
    release = threading.Event()
    thread = threading.Thread(target=lambda: (lock.acquire(), held.set(), release.wait(5), lock.release()))
    thread.start()
    held.wait(5)
    try:
        with pytest.raises(InsufficientGpuMemoryError) as caught:
            server.tts.load_model(QWEN3)
    finally:
        release.set()
        thread.join()

    assert caught.value.code == "insufficient_gpu_memory"
    assert "holds at most 2 big models next to the pinned defaults (OS_GPU_MAX_BIG_MODELS)" in caught.value.message
    assert server.loaded() == {PARAKEET, "kokoro", WHISPER_TURBO, FISH}


def test_a_pinned_default_does_not_count_against_the_cap(monkeypatch):
    monkeypatch.setattr(settings, "tts_model", QWEN3)  # a big pinned default
    server = Server(FakeCard(12288))  # a 12 GB card: two big models, and the pinned one on top
    server.parakeet.load_model(PARAKEET)
    server.manager.load(QWEN3)
    server.tts.load_model(FISH)
    server.tts.load_model(CHATTERBOX_TURBO)
    assert {QWEN3, FISH, CHATTERBOX_TURBO} <= server.loaded()


def test_the_startup_line_names_the_card_and_its_cap():
    guard = GpuMemoryGuard(FakeCard(GB8))
    assert guard.describe() == (
        "GPU memory guard: 8.0 GiB card, 7.6 GiB free; at most 1 big model(s) next to the pinned defaults; "
        "600 MiB headroom"
    )
    assert "no NVIDIA GPU" in GpuMemoryGuard(type("NoGpu", (), {"read": lambda self: None})()).describe()


# ── The probe ────────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_probe_falls_back_to_nvidia_smi_and_to_nothing_without_a_driver(monkeypatch):
    import src.gpu_memory as gpu_memory

    monkeypatch.setattr(gpu_memory, "_nvml_reader", lambda: None)
    monkeypatch.setattr(gpu_memory.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    runs = []

    def run(command, **kwargs):
        runs.append(command)
        return type("Done", (), {"stdout": "5321, 8192\n"})()

    monkeypatch.setattr(gpu_memory.subprocess, "run", run)
    assert GpuMemoryProbe().read() == GpuMemory(free_mb=5321, total_mb=8192)
    assert "--query-gpu=memory.free,memory.total" in runs[0]

    monkeypatch.setattr(gpu_memory.shutil, "which", lambda name: None)
    monkeypatch.setitem(__import__("sys").modules, "torch", None)
    assert GpuMemoryProbe().read() is None


def test_the_probe_never_starts_a_cuda_context_through_torch(monkeypatch):
    import sys

    import src.gpu_memory as gpu_memory

    monkeypatch.setattr(gpu_memory, "_nvml_reader", lambda: None)
    monkeypatch.setattr(gpu_memory, "_nvidia_smi_reader", lambda: None)
    asked = []
    cuda = type("Cuda", (), {
        "is_initialized": staticmethod(lambda: False),
        "mem_get_info": staticmethod(lambda index: asked.append(index) or (1 * 2**30, 8 * 2**30)),
    })
    monkeypatch.setitem(sys.modules, "torch", type("Torch", (), {"cuda": cuda}))
    probe = GpuMemoryProbe()
    assert probe.read() is None and asked == []

    cuda.is_initialized = staticmethod(lambda: True)  # Kokoro loaded on the GPU: the context exists
    assert probe.read() == GpuMemory(free_mb=1024, total_mb=8192)


def test_big_means_two_gib():
    assert BIG_MODEL_MB == 2048
    assert gpu_mb(WHISPER_TURBO) >= BIG_MODEL_MB > gpu_mb(WHISPER_MEDIUM)


# ── Room to grow, locks, fetches and sizes ───────────────────────────────────────────────────────────────────────


def test_a_load_next_to_the_pinned_models_leaves_them_room_to_grow(monkeypatch):
    monkeypatch.setattr(ModelManager, "_growth_mb", REAL_GROWTH_MB)
    kokoro_growth = get_known_model("kokoro").get("gpu_growth_mb")
    assert kokoro_growth, "the registry gives Kokoro's growth"
    growth = settings.stt_parakeet_gpu_mem_limit_mb - gpu_mb(PARAKEET) + kokoro_growth
    # 8192 - 1386 - 1500 - 1230 = 4076 MiB free: Fish's 3300 + 600 fits only while Parakeet's arena is shrunk.
    server = Server(FakeCard(GB8, other_mb=1386))
    server.start_pinned_pair()
    with pytest.raises(ModelLifecycleError) as caught:
        server.manager.load(FISH, keep_pinned=True)
    assert caught.value.details["gpu"]["growth_mb"] == growth
    assert "for the pinned models to grow into" in caught.value.message
    assert FISH not in server.loaded()

    card = FakeCard(GB8, other_mb=8192 - 1500 - 1230 - 3300 - 600 - growth)
    server = Server(card)
    server.start_pinned_pair()
    server.manager.load(FISH, keep_pinned=True)
    card.take(PARAKEET, settings.stt_parakeet_gpu_mem_limit_mb)  # a long transcription
    card.take("kokoro", gpu_mb("kokoro") + kokoro_growth)  # a long text
    assert card.read().free_mb >= settings.os_gpu_headroom_mb


def test_a_pinned_models_own_load_is_not_charged_their_growth(monkeypatch):
    monkeypatch.setattr(ModelManager, "_growth_mb", REAL_GROWTH_MB)
    server = Server(FakeCard(GB8, other_mb=8192 - 1500 - 1230 - 600))
    server.parakeet.load_model(PARAKEET)
    list(server.tts.synthesize(text="Hi.", model="kokoro", voice="af_heart"))
    assert server.kokoro.loaded_at is not None


def test_an_admission_does_not_wait_behind_another_ones_unload(monkeypatch):
    import src.gpu_memory as g
    import src.model_manager as mm

    monkeypatch.setattr(g, "RELEASE_WAIT_S", 2.0)
    monkeypatch.setattr(mm, "RELEASE_WAIT_S", 2.0)
    monkeypatch.setattr(settings, "os_gpu_max_big_models", "0")
    card = FakeCard(GB8, other_mb=0)
    server = Server(card, release_after_reads=10 ** 6)  # Fish never gives its memory back within the wait
    server.manager.gpu_guard = GpuMemoryGuard(card)  # real sleep and clock
    server.start_pinned_pair()
    server.manager.load(FISH, keep_pinned=True)
    first = threading.Thread(target=lambda: pytest.raises(InsufficientGpuMemoryError, server.tts.load_model, QWEN3))
    first.start()
    deadline = time.monotonic() + 5
    while not server.workers["fish"].unloads and time.monotonic() < deadline:
        time.sleep(0.01)
    started = time.perf_counter()
    server.stt.transcribe(b"a", "Systran/faster-whisper-tiny")  # fits in what is free without Fish's memory
    waited = time.perf_counter() - started
    first.join()
    assert server.workers["fish"].unloads == [FISH]
    assert waited < 1.0, f"waited {waited:.2f} s behind the other admission"
    assert "Systran/faster-whisper-tiny" in server.whisper.loaded


def test_the_release_wait_ends_as_soon_as_the_load_fits():
    server = Server(FakeCard(GB16), release_after_reads=10 ** 6)
    server.start_pinned_pair()
    server.manager.load(FISH, keep_pinned=True)
    server.manager.load(QWEN3, keep_pinned=True)
    server.manager.load(CHATTERBOX_TURBO, keep_pinned=True)  # the cap of 2 unloads Fish, the least recently used
    assert server.workers["fish"].unloads == [FISH]
    assert server.sleeps == [], "Turbo fit without Fish's memory: no wait"


def test_an_stt_load_fetches_the_files_before_making_room():
    server = Server(FakeCard(GB8))
    server.start_pinned_pair()
    events: list[str] = []

    def start_fetch(model_id):
        events.append(f"fetch {model_id}")
        done = concurrent.futures.Future()
        done.set_result(model_id)
        return done

    server.whisper.start_fetch = start_fetch
    admit = server.stt.gpu_admission

    def recording_admission(model_id, model_type):
        admission = admit(model_id, model_type)

        @contextlib.contextmanager
        def entered():
            events.append(f"admit {model_id}")
            with admission:
                yield

        return entered()

    server.stt.gpu_admission = recording_admission
    server.stt.load_model(WHISPER_SMALL)
    server.stt.transcribe(b"a", WHISPER_MEDIUM)
    assert events == [f"fetch {WHISPER_SMALL}", f"admit {WHISPER_SMALL}",
                      f"fetch {WHISPER_MEDIUM}", f"admit {WHISPER_MEDIUM}"]


def test_an_idle_model_behind_another_types_operation_is_not_called_busy(monkeypatch):
    monkeypatch.setattr(settings, "os_gpu_max_big_models", "0")
    server = Server(FakeCard(GB8, other_mb=0))
    server.start_pinned_pair()
    server.manager.load(FISH, keep_pinned=True)
    held, release = threading.Event(), threading.Event()

    def hold():
        with server.manager.operation_lock("tts"):
            held.set()
            release.wait(5)

    thread = threading.Thread(target=hold)
    thread.start()
    held.wait(5)
    try:
        with pytest.raises(InsufficientGpuMemoryError) as caught:
            server.stt.transcribe(b"a", WHISPER_TURBO)
    finally:
        release.set()
        thread.join()
    assert f"{FISH} (3.2 GiB, another load or unload is running)" in caught.value.message
    assert "busy" not in caught.value.message
    assert caught.value.details["unloadable"] == [{"model": FISH, "gpu_mb": 3300, "busy": False, "locked": True}]


@pytest.mark.parametrize("reported", [3_300_000_000, 20000])
def test_a_worker_size_past_the_cards_memory_counts_as_unknown(reported):
    from src.tts.external import _health_model_memory_mb

    server = Server(FakeCard(GB16))
    server.start_pinned_pair()
    server.workers["fish"].sizes[FISH] = reported
    server.manager.load(FISH, keep_pinned=True)
    assert FISH in server.loaded()
    assert server.manager.gpu_need_mb(FISH, "tts", GB16) == gpu_mb(FISH)
    assert [r.gpu_mb for r in server.manager._gpu_residents(QWEN3, "tts", GB16) if r.id == FISH] == [gpu_mb(FISH)]
    base = {"id": FISH, "provider": "fish", "sample_rate": 24000, "capabilities": {}}
    assert TTSModelManifest.from_dict({**base, "gpu_memory_mb": 3_300_000_000}).gpu_memory_mb is None
    assert _health_model_memory_mb({"gpu_memory": {"model_mb": 3.3e9}}) is None


def test_a_cpu_model_being_loaded_is_not_counted_on_the_gpu():
    class FakePiper:
        name = "piper"

        def is_model_loaded(self, model_id):
            return False

        def loaded_models(self):
            return []

    server = Server(FakeCard(GB8))
    server.start_pinned_pair()
    server.tts.register_backend("piper", FakePiper())
    with server.tts._request_usage().loading("piper/en_US-amy-medium"):
        residents = server.manager._gpu_residents(WHISPER_TURBO, "stt", GB8)
    assert [r.id for r in residents if r.id.startswith("piper/")] == []


def test_a_cpu_model_is_admitted_without_reading_the_card():
    server = Server(FakeCard(GB8))
    server.start_pinned_pair()
    reads = server.card.reads
    assert server.manager.gpu_admission("piper/en_US-amy-medium", "tts") is None
    assert server.card.reads == reads


def test_the_legacy_stt_load_and_pull_refuse_with_503_insufficient_gpu_memory(monkeypatch):
    from fastapi import HTTPException

    from src.services.models import load_legacy_model, pull_legacy_model

    monkeypatch.setattr(settings, "os_gpu_max_big_models", "0")
    server = Server(FakeCard(GB8, other_mb=4500))
    server.start_pinned_pair()
    for call in (load_legacy_model, pull_legacy_model):
        with pytest.raises(HTTPException) as caught:
            call(model=WHISPER_TURBO, backend_router=server.stt)
        assert caught.value.status_code == 503, call.__name__
        assert caught.value.detail["code"] == "insufficient_gpu_memory"
        assert caught.value.detail["gpu"]["need_mb"] == gpu_mb(WHISPER_TURBO)


def test_first_use_refusals_carry_the_gpu_figures():
    from src.services.stt import _client_error
    from src.services.tts import provider_http_error

    error = InsufficientGpuMemoryError("no room", details={"model": QWEN3, "need_mb": 3500})
    for http in (_client_error(error), provider_http_error(error)):
        assert http.status_code == 503
        assert http.detail == {"message": "no room", "code": "insufficient_gpu_memory",
                               "gpu": {"model": QWEN3, "need_mb": 3500}}


# ── An explicit load of a big TTS model may unload the pinned STT model ──────────────────────────────────────────

BIG_MB = 4454  # about 4.35 GiB


def _owners_card(monkeypatch) -> Server:
    """The 2070 SUPER's figures: 4076 MiB free with Parakeet (1500, grows 804) and Kokoro (1230, grows 300) loaded."""
    monkeypatch.setattr(ModelManager, "_growth_mb", REAL_GROWTH_MB)
    monkeypatch.setattr(ModelManager, "_may_displace_stt", REAL_MAY_DISPLACE)
    server = Server(FakeCard(GB8, other_mb=8192 - 4076 - 1500 - 1230))
    server.workers["qwen3"].sizes[QWEN3] = BIG_MB
    server.start_pinned_pair()
    assert server.card.read().free_mb == 4076
    return server


def test_an_explicit_big_load_unloads_the_idle_pinned_stt_model_and_says_so(monkeypatch):
    server = _owners_card(monkeypatch)

    info = server.manager.load(QWEN3, keep_pinned=True)

    assert server.loaded() == {"kokoro", QWEN3}
    assert info.notice == "Parakeet was unloaded to make room; it reloads on the next transcription."
    assert info.to_dict()["notice"] == info.notice
    row = server.manager.status(PARAKEET)
    assert row.state != "loaded" and row.notice == info.notice
    # Kokoro can still grow and the headroom stays free.
    server.card.take("kokoro", gpu_mb("kokoro") + get_known_model("kokoro")["gpu_growth_mb"])
    assert server.card.read().free_mb >= settings.os_gpu_headroom_mb


def test_an_explicit_breeze_load_on_an_8_gb_card_unloads_the_idle_pinned_stt_model(monkeypatch):
    """Breeze TTS 2 (Q8_0) holds 4450 MiB: next to Parakeet and Kokoro on the 2070 SUPER only once Parakeet is
    unloaded, which a load someone asked for may do. It comes back on the next transcription."""
    server = _owners_card(monkeypatch)

    info = server.manager.load(BREEZE, keep_pinned=True)

    assert server.loaded() == {"kokoro", BREEZE}
    assert info.notice == "Parakeet was unloaded to make room; it reloads on the next transcription."
    server.card.take("kokoro", gpu_mb("kokoro") + get_known_model("kokoro")["gpu_growth_mb"])
    assert server.card.read().free_mb >= settings.os_gpu_headroom_mb


class FakePocket(FakeKokoro):
    """Pocket TTS, in-process on the CPU."""

    name = "pocket-tts"

    def __init__(self, card: FakeCard) -> None:
        super().__init__(card, device="cpu")

    def load_model(self, model_id: str = "pocket-tts") -> None:
        self.loaded_at = self.loaded_at or time.time()

    def unload_model(self, model_id: str = "pocket-tts") -> None:
        self.loaded_at = None

    def loaded_models(self) -> list[TTSLoadedModelInfo]:
        return [TTSLoadedModelInfo(model="pocket-tts", backend="pocket-tts", device="cpu", loaded_at=self.loaded_at,
                                   last_used_at=self.loaded_at)] if self.loaded_at else []


def test_models_load_of_a_worker_tts_model_keeps_the_pinned_kokoro_and_unloads_the_other_tts_models(monkeypatch):
    """Models › Load (explicit, no keep_pinned): the pinned Kokoro stays loaded, another loaded TTS model is
    unloaded, and only the pinned STT model may make room."""
    server = _owners_card(monkeypatch)
    pocket = FakePocket(server.card)
    server.tts.register_backend("pocket-tts", pocket)
    pocket.load_model()
    assert server.loaded() == {PARAKEET, "kokoro", "pocket-tts"}

    info = server.manager.load(BREEZE, user=True)

    assert server.loaded() == {"kokoro", BREEZE}
    assert info.notice == "Parakeet was unloaded to make room; it reloads on the next transcription."


def test_breeze_downloads_its_weights_before_the_guard_makes_room(monkeypatch):
    """A first Breeze load downloads about 3.6 GB first, which takes minutes: meanwhile Parakeet stays loaded and
    transcribes, and no memory is reserved. Only the load itself makes room."""
    server = _owners_card(monkeypatch)
    worker = server.workers["breeze"]
    during = {}

    def downloading():
        during["loaded"] = server.loaded()
        during["reserved"] = dict(server.manager.gpu_guard._reserved)
        during["transcript"] = server.stt.transcribe(b"a", PARAKEET)

    worker.on_download = downloading
    info = server.manager.load(BREEZE, keep_pinned=True, user=True)

    assert worker.calls[:2] == ["/v1/models/download", "/v1/models/load"]
    assert during["loaded"] == {PARAKEET, "kokoro"}, "nothing is unloaded for a download"
    assert during["transcript"]
    assert during["reserved"] == {}, "no memory is held back for a download"
    assert server.loaded() == {"kokoro", BREEZE}
    assert info.notice == "Parakeet was unloaded to make room; it reloads on the next transcription."


def test_a_worker_without_the_download_call_downloads_as_it_loads(monkeypatch):
    server = _owners_card(monkeypatch)
    worker = server.workers["qwen3"]
    server.manager.load(QWEN3, keep_pinned=True, user=True)
    assert worker.calls == ["/v1/models/download", "/v1/models/load"], "asked once, then it loads as before"
    assert server.loaded() == {"kokoro", QWEN3}


def test_a_busy_pinned_stt_model_is_not_unloaded(monkeypatch):
    server = _owners_card(monkeypatch)
    server.parakeet.busy.add(PARAKEET)

    with pytest.raises(ModelLifecycleError) as caught:
        server.manager.load(QWEN3, keep_pinned=True)

    assert caught.value.code == "insufficient_gpu_memory"
    assert f"{PARAKEET} (1.5 GiB, busy)" in caught.value.message
    assert server.loaded() == {PARAKEET, "kokoro"}


def test_loads_nobody_asked_for_never_unload_a_pinned_model(monkeypatch):
    server = _owners_card(monkeypatch)
    for load in (
        lambda: server.manager.preload(QWEN3, "tts"),
        lambda: server.tts.load_model(QWEN3),  # a restore, or a load by another route
        lambda: server.manager.load(QWEN3, _evict_others=False),  # a download by loading
    ):
        with pytest.raises((InsufficientGpuMemoryError, ModelLifecycleError)):
            load()
        assert server.loaded() == {PARAKEET, "kokoro"}
    with pytest.raises(InsufficientGpuMemoryError):
        server.stt.transcribe(b"a", "Systran/faster-whisper-large-v3")  # a first-use STT load
    assert server.loaded() == {PARAKEET, "kokoro"}


def test_the_pinned_tts_model_is_never_unloaded(monkeypatch):
    monkeypatch.setattr(ModelManager, "_growth_mb", REAL_GROWTH_MB)
    monkeypatch.setattr(ModelManager, "_may_displace_stt", REAL_MAY_DISPLACE)
    server = Server(FakeCard(GB8, other_mb=8192 - 4076 - 1500 - 1230 + 1000))  # too little even without Parakeet
    server.workers["qwen3"].sizes[QWEN3] = BIG_MB
    server.start_pinned_pair()

    with pytest.raises(ModelLifecycleError):
        server.manager.load(QWEN3, keep_pinned=True)

    # Unloading Kokoro too would make room (3076 + 1500 + 804 + 1230 + 300 MiB for 6158), but it stays.
    assert server.loaded() == {"kokoro", PARAKEET}


# ── A conversation (Talk) keeps its STT and voice models together ────────────────────────────────────


def _quiet_card(monkeypatch) -> Server:
    """The same card with little else on it (500 MiB): Breeze fits next to Parakeet, its growth and the headroom once
    Kokoro is unloaded, and not with Kokoro."""
    monkeypatch.setattr(ModelManager, "_growth_mb", REAL_GROWTH_MB)
    monkeypatch.setattr(ModelManager, "_may_displace_stt", REAL_MAY_DISPLACE)
    server = Server(FakeCard(GB8, other_mb=500))
    server.start_pinned_pair()
    return server


def test_a_conversations_voice_model_makes_room_with_the_idle_default_voice_and_keeps_the_stt_model(monkeypatch):
    """Breeze, Parakeet and Kokoro don't fit an 8 GB card together. A conversation transcribes at every turn, so the
    load of its voice model unloads the idle default voice, not the STT model, and says so."""
    server = _quiet_card(monkeypatch)

    info = server.manager.load(BREEZE, user=True, conversation=True)

    assert server.loaded() == {PARAKEET, BREEZE}
    assert info.notice == "Kokoro was unloaded to make room; it reloads on its next use."
    assert server.manager.status("kokoro").notice == info.notice
    # Parakeet can still grow to its cap and the headroom stays free.
    server.card.take(PARAKEET, settings.stt_parakeet_gpu_mem_limit_mb)
    assert server.card.read().free_mb >= settings.os_gpu_headroom_mb


def test_a_conversations_voice_model_that_does_not_fit_beside_the_stt_model_loads_as_any_other(monkeypatch):
    """With more on the card (the 2070 SUPER's usual figures), Breeze doesn't fit next to Parakeet with its growth
    and the headroom even without Kokoro: it loads as any big model does, Parakeet making room. The conversation's
    first transcription then brings Parakeet back (the held-model test below)."""
    server = _owners_card(monkeypatch)

    info = server.manager.load(BREEZE, user=True, conversation=True)

    assert server.loaded() == {"kokoro", BREEZE}
    assert info.notice == "Parakeet was unloaded to make room; it reloads on the next transcription."


def test_a_conversations_voice_model_that_fits_nowhere_is_refused_and_nothing_is_unloaded(monkeypatch):
    monkeypatch.setattr(ModelManager, "_growth_mb", REAL_GROWTH_MB)
    monkeypatch.setattr(ModelManager, "_may_displace_stt", REAL_MAY_DISPLACE)
    server = Server(FakeCard(GB8, other_mb=8192 - 4076 - 1500 - 1230 + 1500))
    server.start_pinned_pair()

    with pytest.raises(ModelLifecycleError) as refused:
        server.manager.load(BREEZE, user=True, conversation=True)

    assert refused.value.code == "insufficient_gpu_memory"
    assert server.loaded() == {"kokoro", PARAKEET}


def test_a_model_a_conversation_holds_is_not_unloaded_for_the_next_transcription_the_idle_default_voice_is(monkeypatch):
    """Breeze was loaded the usual way (Parakeet made room). The conversation holds it, so its first transcription
    brings Parakeet back by unloading the idle Kokoro: before, it unloaded Breeze, and the reply had no voice."""
    server = _owners_card(monkeypatch)
    server.manager.load(BREEZE, user=True)
    assert server.loaded() == {"kokoro", BREEZE}
    release = server.manager.hold(BREEZE)

    assert server.stt.transcribe(b"a", PARAKEET) == {"text": "ok"}

    assert server.loaded() == {BREEZE, PARAKEET}
    assert server.workers["breeze"].unloads == []
    assert server.manager.status("kokoro").notice == "Kokoro was unloaded to make room; it reloads on its next use."
    # The conversation is over: the default voice comes back on its next use, and the idle big model goes.
    release()
    release()   # twice is harmless
    assert not server.manager.is_held(BREEZE)
    list(server.tts.synthesize("Hello.", "kokoro", "af_heart"))
    assert server.loaded() == {"kokoro", PARAKEET}
    assert server.manager.status("kokoro").notice is None


def test_a_held_stt_model_makes_no_room_so_a_conversation_lets_go_of_its_own_for_its_voice_model(monkeypatch):
    """A reply loads a voice model that was unloaded while the conversation holds its STT model. On the 2070 SUPER
    the two don't fit in that order: held, Parakeet stays and the load is refused; let go of, it makes room, and the
    next turn loads it back next to the held voice model."""
    server = _owners_card(monkeypatch)
    release_stt = server.manager.hold(PARAKEET)
    release_voice = server.manager.hold(BREEZE)

    with pytest.raises(ModelLifecycleError) as refused:
        server.manager.load(BREEZE, user=True, conversation=True)
    assert refused.value.code == "insufficient_gpu_memory" and "Not enough GPU memory" in refused.value.message
    assert server.loaded() == {"kokoro", PARAKEET}

    release_stt()
    server.manager.load(BREEZE, user=True, conversation=True)
    release_stt = server.manager.hold(PARAKEET)
    assert server.loaded() == {"kokoro", BREEZE}
    assert server.stt.transcribe(b"a", PARAKEET) == {"text": "ok"}
    assert server.loaded() == {BREEZE, PARAKEET}
    assert server.workers["breeze"].unloads == []
    release_stt()
    release_voice()


def test_an_in_process_model_that_frees_less_than_its_size_is_not_waited_for_as_a_worker_is(monkeypatch):
    """Kokoro keeps its CUDA context when it unloads, so about 900 of its 1230 MiB come back. A load that then
    doesn't fit waited the 20 s a worker's process may take to end before it went on."""
    monkeypatch.setattr(ModelManager, "_growth_mb", REAL_GROWTH_MB)
    monkeypatch.setattr(ModelManager, "_may_displace_stt", REAL_MAY_DISPLACE)
    card = FakeCard(GB8, other_mb=600 + 340)
    server = Server(card)
    now = [0.0]

    def sleep(seconds: float) -> None:
        server.sleeps.append(seconds)
        now[0] += seconds

    server.manager.gpu_guard = GpuMemoryGuard(card, sleep=sleep, clock=lambda: now[0])
    server.start_pinned_pair()
    card.take("kokoro", gpu_mb("kokoro") - 340)   # the other 340 MiB stay taken when it unloads

    info = server.manager.load(BREEZE, user=True, conversation=True)

    assert server.loaded() == {BREEZE}, "it didn't fit next to Parakeet, so it loaded as any other model"
    assert info.notice is not None and "Parakeet" in info.notice
    assert sum(server.sleeps) <= 2.5, f"waited {sum(server.sleeps):.1f} s for memory an in-process model doesn't hold"
    assert server.stt.transcribe(b"a", PARAKEET) == {"text": "ok"}
    assert server.loaded() == {BREEZE, PARAKEET}


def test_load_ahead_loads_the_stt_model_as_its_first_use_would_and_leaves_a_loaded_one_alone(monkeypatch):
    server = Server(FakeCard(GB8))
    server.kokoro.load_model()

    server.manager.load_ahead(PARAKEET)
    assert server.loaded() == {"kokoro", PARAKEET}
    loaded_at = server.parakeet.loaded[PARAKEET]
    server.manager.load_ahead(PARAKEET)
    assert server.parakeet.loaded[PARAKEET] == loaded_at


def test_a_refusal_says_how_much_of_the_card_other_programs_hold_when_that_is_a_models_worth(monkeypatch):
    """Another program's model on the card (an LLM, an embedding model) is why a voice model stops fitting: the
    refusal names the figure. A desktop's few hundred MiB aren't worth a mention."""
    monkeypatch.setattr(ModelManager, "_growth_mb", REAL_GROWTH_MB)
    monkeypatch.setattr(ModelManager, "_may_displace_stt", REAL_MAY_DISPLACE)
    server = Server(FakeCard(GB8, other_mb=740 + 3404))
    server.start_pinned_pair()
    with pytest.raises(ModelLifecycleError) as refused:
        server.manager.load(BREEZE, user=True, conversation=True)
    # A lower bound: what the pinned models may still grow into is counted as theirs, not as another program's.
    assert "close other programs that use the GPU (they hold at least 3.0 GiB), or choose" in refused.value.message
    assert server.loaded() == {"kokoro", PARAKEET}

    usual = _owners_card(monkeypatch)   # 1386 MiB of desktop
    usual.card.take(PARAKEET, settings.stt_parakeet_gpu_mem_limit_mb)   # grown to its cap: still this server's
    release = usual.manager.hold(PARAKEET)
    with pytest.raises(ModelLifecycleError) as refused:
        usual.manager.load(BREEZE, user=True, conversation=True)
    release()
    assert "lose other programs that use the GPU, or choose" in refused.value.message


def test_a_conversation_that_switches_worker_voices_unloads_the_old_one_once_and_does_not_wait_for_it(monkeypatch):
    """Qwen3 and Parakeet are loaded; Talk starts with Breeze, which doesn't fit next to Parakeet. The try next to
    the STT model unloaded Qwen3, waited the 20 s a worker's release may take, loaded Qwen3 back, and the second
    try unloaded it again."""
    import src.model_manager as mm

    server = _owners_card(monkeypatch)
    now = [0.0]

    def sleep(seconds: float) -> None:
        server.sleeps.append(seconds)
        now[0] += seconds

    server.manager.gpu_guard = GpuMemoryGuard(server.card, sleep=sleep, clock=lambda: now[0])
    # The try next to the STT model waits this long for a worker's release, not RELEASE_WAIT_S (real time here).
    monkeypatch.setattr(mm, "BESIDE_STT_RELEASE_WAIT_S", 0.0)
    server.manager.load(QWEN3, user=True, conversation=True)
    release = server.manager.hold(QWEN3)
    server.stt.transcribe(b"a", PARAKEET)
    release()
    assert server.loaded() == {QWEN3, PARAKEET}
    server.sleeps.clear()
    qwen3 = server.workers["qwen3"]
    loads_before = len(qwen3.loads)

    server.manager.load(BREEZE, user=True, conversation=True)

    assert BREEZE in server.loaded() and QWEN3 not in server.loaded()
    assert qwen3.unloads == [QWEN3] and len(qwen3.loads) == loads_before, "unloaded once, never loaded back"
    assert sum(server.sleeps) <= 5.0, f"waited {sum(server.sleeps):.1f} s"
    assert server.manager._worker_releasing() and not server.manager._worker_releasing(0.0)


def test_a_voice_model_another_conversation_holds_is_not_unloaded_by_a_conversations_load(monkeypatch):
    monkeypatch.setattr(ModelManager, "_growth_mb", REAL_GROWTH_MB)
    monkeypatch.setattr(ModelManager, "_may_displace_stt", REAL_MAY_DISPLACE)
    monkeypatch.setattr(settings, "os_gpu_max_big_models", "0")
    server = Server(FakeCard(24 * 1024, other_mb=500))
    server.start_pinned_pair()
    server.manager.load(QWEN3, user=True, conversation=True)
    release = server.manager.hold(QWEN3)

    server.manager.load(BREEZE, user=True, conversation=True)

    assert {QWEN3, BREEZE} <= server.loaded()
    assert server.workers["qwen3"].unloads == []
    release()
    server.manager.load(FISH, user=True)   # nobody holds them now: a load replaces them, as before
    assert server.loaded() == {"kokoro", PARAKEET, FISH}


def test_the_default_voice_coming_back_does_not_stop_the_stt_model_from_making_room(monkeypatch):
    """The 60 s in which a model can't unload the STT model that just came back for it are for an STT model that
    came back. Kokoro coming back after a conversation set them too, and Speak's load of Breeze was refused."""
    import src.model_manager as mm

    monkeypatch.setattr(mm, "RELEASE_WAIT_S", 0.0)
    server = _quiet_card(monkeypatch)
    server.manager.load(BREEZE, user=True, conversation=True)
    assert server.loaded() == {PARAKEET, BREEZE}
    list(server.tts.synthesize("Hello.", "kokoro", "af_heart"))
    assert server.loaded() == {"kokoro", PARAKEET}

    server.manager.load(BREEZE)

    assert server.loaded() == {"kokoro", BREEZE}


def test_a_held_model_is_never_unloaded_as_idle_and_two_holds_need_two_releases(monkeypatch):
    server = _quiet_card(monkeypatch)
    server.manager.load(BREEZE, user=True, conversation=True)
    breeze = next(m for m in server.manager.list_loaded() if m.id == BREEZE)
    first, second = server.manager.hold(BREEZE), server.manager.hold(BREEZE)

    assert server.manager._unload_if_idle(breeze) is False
    first()
    assert server.manager._unload_if_idle(breeze) is False, "another conversation still holds it"
    second()
    assert server.manager._unload_if_idle(breeze) is True
    assert BREEZE not in server.loaded()


def test_the_default_voice_stays_when_it_is_the_one_a_conversation_speaks_with(monkeypatch):
    """A conversation that speaks with Kokoro holds Kokoro: nothing unloads it, and no other voice is held, so a
    transcription that doesn't fit is refused as before."""
    monkeypatch.setattr(ModelManager, "_growth_mb", REAL_GROWTH_MB)
    monkeypatch.setattr(ModelManager, "_may_displace_stt", REAL_MAY_DISPLACE)
    server = Server(FakeCard(GB8, other_mb=8192 - 1230 - 1000))   # room for Kokoro and little more
    server.kokoro.load_model()
    release = server.manager.hold("kokoro")

    with pytest.raises(InsufficientGpuMemoryError):
        server.stt.transcribe(b"a", PARAKEET)

    assert server.loaded() == {"kokoro"}
    release()


def test_the_next_transcription_brings_the_stt_model_back_and_unloads_the_idle_big_model(monkeypatch):
    server = _owners_card(monkeypatch)
    server.manager.load(QWEN3, keep_pinned=True)

    assert server.stt.transcribe(b"a", PARAKEET) == {"text": "ok"}

    assert server.loaded() == {PARAKEET, "kokoro"}
    assert server.workers["qwen3"].unloads == [QWEN3]
    assert server.manager.status(PARAKEET).notice is None


def test_the_same_big_model_does_not_unload_the_stt_model_again_right_after_it_came_back(monkeypatch):
    import src.model_manager as mm

    monkeypatch.setattr(mm, "RELEASE_WAIT_S", 0.0)  # Qwen3 gives its memory back at once
    server = _owners_card(monkeypatch)
    server.manager.load(QWEN3, keep_pinned=True)
    server.stt.transcribe(b"a", PARAKEET)

    with pytest.raises(ModelLifecycleError):
        server.manager.load(QWEN3, keep_pinned=True)  # Speak loading its model again
    assert server.loaded() == {PARAKEET, "kokoro"}

    server.manager.load(QWEN3, keep_pinned=True, user=True)  # Models › Load
    assert server.loaded() == {"kokoro", QWEN3}

    server.stt.transcribe(b"a", PARAKEET)
    monkeypatch.setattr(mm, "DISPLACE_COOLDOWN_S", 0.0)
    server.manager.load(QWEN3, keep_pinned=True)
    assert server.loaded() == {"kokoro", QWEN3}


def test_the_legacy_tts_load_may_unload_the_stt_model_and_says_so(monkeypatch):
    from src.services.tts import load_tts_model

    server = _owners_card(monkeypatch)
    response = load_tts_model(
        settings=settings, tts_router=server.tts, model_id=QWEN3, make_room=server.manager.make_room_for,
    )
    assert response["notice"].startswith("Parakeet was unloaded to make room")
    assert QWEN3 in server.loaded() and PARAKEET not in server.loaded()


def test_models_load_passes_a_persons_load_on_as_explicit(monkeypatch):
    import asyncio

    from src.services.models import ModelProgressService

    server = _owners_card(monkeypatch)
    server.manager.load(QWEN3, keep_pinned=True)
    server.stt.transcribe(b"a", PARAKEET)  # the STT model is back: only a person's load may unload it again

    row = asyncio.run(ModelProgressService().load(
        model_id=QWEN3, model_manager=server.manager, keep_pinned=True, user=True,
    ))

    assert row["state"] == "loaded"
    assert row["notice"].startswith("Parakeet was unloaded to make room")


def test_models_load_passes_a_conversations_load_on(monkeypatch):
    """POST /api/models/{id}/load?conversation=true, as Talk sends it: the idle default voice makes room and the STT
    model stays."""
    import asyncio

    from src.services.models import ModelProgressService

    server = _quiet_card(monkeypatch)

    row = asyncio.run(ModelProgressService().load(
        model_id=BREEZE, model_manager=server.manager, user=True, conversation=True,
    ))

    assert row["state"] == "loaded" and server.loaded() == {PARAKEET, BREEZE}
    assert row["notice"] == "Kokoro was unloaded to make room; it reloads on its next use."


# ── Overlapping loads ──


@pytest.fixture
def overlap_settings(monkeypatch):
    monkeypatch.setattr(settings, "os_gpu_memory_guard", True)
    monkeypatch.setattr(settings, "os_gpu_headroom_mb", 600)
    monkeypatch.setattr(settings, "os_gpu_max_big_models", "auto")
    monkeypatch.setattr(settings, "os_pin_default_models", True)
    monkeypatch.setattr(settings, "stt_model", "nvidia/parakeet-tdt-0.6b-v2")
    monkeypatch.setattr(settings, "tts_model", "kokoro")
    monkeypatch.setattr(settings, "tts_enabled", True)
    monkeypatch.setattr(settings, "stt_device", "cuda")
    monkeypatch.setattr(settings, "tts_device", "cuda")
    monkeypatch.setattr(ModelManager, "_growth_mb", staticmethod(lambda model_id, gpu_mb: 0))
    monkeypatch.setattr(ModelManager, "_may_displace_stt", lambda self, model_id, model_type: False)


def _big(server: Server) -> set[str]:
    return {m.id for m in server.manager.list_loaded() if gpu_mb(m.id) >= BIG_MODEL_MB}


@pytest.mark.usefixtures("overlap_settings")
def test_overlapping_big_loads_respect_the_cap():
    """A speech model loading in its worker while a transcription loads Whisper: a load admitted but still
    running counts toward OS_GPU_MAX_BIG_MODELS."""
    server = Server(FakeCard(GB8, other_mb=0))      # empty 8 GiB card: both fit by memory, the cap alone decides
    worker = server.workers["qwen3"]
    real_open = worker.open
    in_load, finish_load = threading.Event(), threading.Event()

    def slow_open(request, timeout=None):
        if request.full_url.endswith("/v1/models/load"):
            in_load.set()
            assert finish_load.wait(30)
        return real_open(request, timeout)

    server.tts._backends["qwen3"]._opener.open = slow_open
    errors: list[BaseException] = []

    def load_qwen():
        try:
            server.tts.load_model(QWEN3)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=load_qwen)
    thread.start()
    assert in_load.wait(30), "the Qwen3 load never reached its worker"
    refused = None
    try:
        server.stt.transcribe(b"a", WHISPER_TURBO)  # first use: admitted while Qwen3 is still loading
    except InsufficientGpuMemoryError as exc:
        refused = exc                               # a refusal honours the cap too
    finally:
        finish_load.set()
        thread.join(30)
    assert not errors, errors
    big = _big(server)
    assert len(big) <= 1, (
        f"OS_GPU_MAX_BIG_MODELS=auto allows 1 big model on an 8 GiB card, but {sorted(big)} are loaded together "
        f"(refused={refused!r})"
    )


class _FreeCard:
    def __init__(self, free_mb: int, total_mb: int = 8192) -> None:
        self.free_mb, self.total_mb = free_mb, total_mb

    def read(self) -> GpuMemory:
        return GpuMemory(free_mb=self.free_mb, total_mb=self.total_mb)


@pytest.mark.usefixtures("overlap_settings")
def test_admission_waits_for_another_admissions_unload(monkeypatch):
    """Load A is unloading the one idle model, whose memory fits A and B. Load B waits for that unload instead
    of being refused."""
    monkeypatch.setattr(settings, "os_gpu_max_big_models", "0")
    card = _FreeCard(free_mb=200)
    guard = GpuMemoryGuard(card, sleep=lambda _s: time.sleep(0.01))
    loaded = {"idle-old": 6000}                      # one idle model holding 6000 MiB
    unloading, finish_unload = threading.Event(), threading.Event()

    def residents():
        return [GpuResident(id=m, type="stt", gpu_mb=mb, last_used_at=1.0) for m, mb in loaded.items()]

    def unload_idle(resident):
        unloading.set()
        assert finish_unload.wait(30)
        card.free_mb += loaded.pop(resident.id)      # the memory comes back when the unload ends
        return True

    results: dict[str, object] = {}

    def load(name: str, need: int) -> None:
        try:
            with guard.admission(name, need, residents=residents, unload_idle=unload_idle):
                results[name] = "admitted"
        except InsufficientGpuMemoryError as exc:
            results[name] = exc

    first = threading.Thread(target=load, args=("model-a", 1000))
    first.start()
    assert unloading.wait(30)
    second = threading.Thread(target=load, args=("model-b", 1000))   # 1000 + 600 fits in the 6200 about to be free
    second.start()
    second.join(2.0)                                 # B is still waiting here
    early = results.get("model-b")
    finish_unload.set()
    first.join(30)
    second.join(30)
    assert results.get("model-a") == "admitted"
    assert not isinstance(early, InsufficientGpuMemoryError), (
        f"model-b was refused while the only idle model was being unloaded for model-a: {early}"
    )
    assert results.get("model-b") == "admitted", results.get("model-b")


@pytest.mark.usefixtures("overlap_settings")
def test_the_cap_never_unloads_for_a_load_that_cannot_fit(monkeypatch):
    """A load that would not fit even with every idle model unloaded unloads none, the cap's idle big model
    included."""
    card = _FreeCard(free_mb=1000, total_mb=8192)        # 8 GiB card: OS_GPU_MAX_BIG_MODELS=auto is 1
    guard = GpuMemoryGuard(card, sleep=lambda _s: None)
    loaded = {"whisper-turbo": 2100}                  # one idle big model
    unloaded: list[str] = []

    def residents():
        return [GpuResident(id=m, type="stt", gpu_mb=mb, last_used_at=1.0) for m, mb in loaded.items()]

    def unload_idle(resident):
        unloaded.append(resident.id)
        card.free_mb += loaded.pop(resident.id)
        return True

    with pytest.raises(InsufficientGpuMemoryError):   # 5200 + 600 can't fit in 1000 + 2100
        with guard.admission("qwen3-1.7b", 5200, residents=residents, unload_idle=unload_idle):
            pass
    assert unloaded == [], f"the load was refused, yet {unloaded} was unloaded for it"

class _RCard:
    def __init__(self, free_mb, total_mb=8192):
        self.free_mb, self.total_mb = free_mb, total_mb

    def read(self):
        return GpuMemory(free_mb=self.free_mb, total_mb=self.total_mb)


@pytest.mark.usefixtures("overlap_settings")
def test_a_big_model_another_admission_is_unloading_still_counts_toward_the_cap():
    """cap 1: A picks idle big X to unload; B (big) arrives while that unload runs, and the unload comes back
    LOCKED, so X stays. B waits for the unload's outcome (up to ADMISSION_WAIT_S) instead of passing the cap."""
    card = _RCard(free_mb=6000)
    now = [0.0]
    guard = GpuMemoryGuard(card, sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    loaded = {"X": 2100}
    log = []

    def residents():
        return [GpuResident(id=m, type="stt", gpu_mb=mb, last_used_at=1.0) for m, mb in loaded.items()]

    def unload_b(resident):
        log.append(("B unloads", resident.id))
        return False

    def unload_a(resident):
        log.append(("A unloads", resident.id))
        # B starts meanwhile (another thread in real use; the guard's lock isn't held here)
        try:
            with guard.admission("B", 2100, residents=residents, unload_idle=unload_b):
                loaded["B"] = 2100
                card.free_mb -= 2100
            log.append("B admitted")
        except InsufficientGpuMemoryError as exc:
            log.append(("B refused", str(exc)[:80]))
        return LOCKED  # B's load holds the STT lock: X can't be unloaded now

    try:
        with guard.admission("A", 2100, residents=residents, unload_idle=unload_a):
            loaded["A"] = 2100
        log.append("A admitted")
    except InsufficientGpuMemoryError as exc:
        log.append(("A refused", str(exc)[:80]))
    big = sorted(m for m, mb in loaded.items() if mb >= 2048)
    assert len(big) <= 1, f"cap 1 but loaded together: {big}; log={log}"


@pytest.mark.usefixtures("overlap_settings")
def test_a_pinned_big_model_still_loading_does_not_count_toward_the_cap():
    """cap 1 "next to the pinned defaults": a pinned big default that is still loading doesn't count."""
    card = _RCard(free_mb=8000)
    guard = GpuMemoryGuard(card, sleep=lambda _s: None)
    loaded: dict = {}

    def residents():
        return [GpuResident(id=m, type="stt", gpu_mb=mb, last_used_at=1.0, pinned=(m == "P"))
                for m, mb in loaded.items()]

    result = {}
    with guard.admission("P", 2100, residents=residents, unload_idle=lambda r: False, pinned=True):
        try:
            with guard.admission("Q", 2100, residents=residents, unload_idle=lambda r: False):
                result["Q"] = "admitted"
        except InsufficientGpuMemoryError as exc:
            result["Q"] = str(exc)
    loaded["P"] = 2100
    # once P is loaded, Q fits under the cap:
    with guard.admission("Q", 2100, residents=residents, unload_idle=lambda r: False):
        result["Q after"] = "admitted"
    assert result["Q"] == "admitted", result


@pytest.mark.usefixtures("overlap_settings")
def test_a_load_that_only_fits_after_another_unload_waits_instead_of_unloading_more():
    """A is unloading X. B fits only with X gone, not by unloading idle Y: it unloads nothing."""
    card = _RCard(free_mb=500, total_mb=24576)
    def sleep(_s):
        raise TimeoutError("B waits")
    guard = GpuMemoryGuard(card, sleep=sleep)
    loaded = {"X": 3000, "Y": 1000}
    unloaded = []

    def residents():
        return [GpuResident(id=m, type="stt", gpu_mb=mb, last_used_at=1.0 if m == "X" else 2.0)
                for m, mb in loaded.items()]

    def unload_b(resident):
        unloaded.append(resident.id)
        card.free_mb += loaded.pop(resident.id)
        return True

    out = {}

    def unload_a(resident):
        # B needs 2500+600: free 500 + Y 1000 < 3100, but X (3000, being unloaded by A) would give room
        try:
            with guard.admission("B", 2500, residents=residents, unload_idle=unload_b):
                out["B"] = "admitted"
        except InsufficientGpuMemoryError:
            out["B"] = "refused"
        except TimeoutError:
            out["B"] = "waited"
        card.free_mb += loaded.pop(resident.id)
        return True

    # B runs inside A's unload here, so it can't see that unload end: its first decision is what is checked
    try:
        with guard.admission("A", 2800, residents=residents, unload_idle=unload_a):
            out["A"] = "admitted"
    except InsufficientGpuMemoryError:
        out["A"] = "refused"
    assert unloaded == [], f'B unloaded {unloaded} while it could not fit without X: {out}'
