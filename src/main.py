"""Open Speech application factory and runtime entrypoint."""

from __future__ import annotations

import asyncio
import logging
import reprlib
import shutil
import sys
import time
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from itertools import islice
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from src import assistant
from src.auth import core as accounts
from src.auth import ownership
from src.batch.store import BatchJobStore
from src.batch.worker import BatchWorker, recover_interrupted_jobs
from src.cache.tts_cache import PCM_SAMPLE_RATE, get_shared_tts_cache
from src.composer import MultiTrackComposer
from src.config import settings
from src.conversation import ConversationManager
from src.diarization.pyannote_diarizer import (
    PyannoteDiarizer,
    attach_text_to_speakers,
    unload_pipelines,
)
from src.history import HistoryManager
from src.lifecycle import ModelLifecycleManager
from src.live_tts.server import live_session_active
from src.log_redaction import install_query_secret_filter
from src.middleware import SecurityMiddleware, cors_headers, create_auth_router, hardening_headers
from src.model_manager import ModelManager
from src.profiles import ProfileManager
from src.pronunciation.dictionary import PronunciationDictionary
from src.reader.media import MediaSigner
from src.reader.renderer import ReaderRenderer, named_voice_key, post_processing_key
from src.reader.store import ReaderStore
from src.router import await_fetch
from src.router import router as backend_router
from src.routes import assistant as assistant_routes
from src.routes import batch as batch_routes
from src.routes import health as health_routes
from src.routes import models as model_routes
from src.routes import reader as reader_routes
from src.routes import realtime as realtime_routes
from src.routes import server as server_routes
from src.routes import streaming as streaming_routes
from src.routes import stt as stt_routes
from src.routes import studio as studio_routes
from src.routes import tts as tts_routes
from src.routes import web as web_routes
from src.services import models as model_service
from src.services import stt as stt_service
from src.services import tts as tts_service
from src.storage import claim_legacy_rows, init_db, once
from src.tts.pipeline import encode_with_ffmpeg
from src.tts.router import TTSRouter
from src.utils.text import repair_surrogates
from src.voice_library import VoiceLibraryManager

LOG_FORMAT = "%(asctime)s %(name)s %(levelname)s %(message)s"
# At OS_LOG_LEVEL=DEBUG these stay at INFO. Their DEBUG lines are wire detail: connection traces, URLs with their query
# strings, every request header (websockets prints Authorization), JIT compiler steps by the thousand, a line per
# multipart callback. Their INFO lines, such as httpx's one per request, stay.
QUIET_DEBUG_LOGGERS = ("httpx", "httpcore", "h11", "urllib3", "numba", "multipart", "python_multipart", "websockets")


def configure_logging(level: str) -> None:
    """Log at OS_LOG_LEVEL (DEBUG, INFO, WARNING or ERROR); at DEBUG, QUIET_DEBUG_LOGGERS stay at INFO.

    Above DEBUG every logger follows the root as before, so the default INFO changes nothing. At every level,
    uvicorn's lines show the values of api_key, ticket, exp and sig in a query string as ***.
    """
    logging.basicConfig(level=level, format=LOG_FORMAT)
    if logging.getLevelNamesMapping()[level] < logging.INFO:
        for name in QUIET_DEBUG_LOGGERS:
            logging.getLogger(name).setLevel(logging.INFO)
    install_query_secret_filter()


def uvicorn_log_level(level: str) -> str:
    """uvicorn's log_level for OS_LOG_LEVEL, so its access log follows; never below "info".

    uvicorn has no DEBUG lines of its own. At "debug" its websockets protocol, which logs to uvicorn.error, prints
    each handshake's request headers (Authorization: Bearer <API token> among them) and every frame.
    """
    return "info" if level == "DEBUG" else level.lower()


configure_logging(settings.os_log_level)
logger = logging.getLogger("open-speech")

__version__ = "0.20.0"
STATIC_DIR = Path(__file__).parent / "static"


def get_runtime_version() -> str:
    """Return the running app version from package metadata, with a safe fallback."""
    try:
        return package_version("open-speech")
    except PackageNotFoundError:
        return __version__


def _suffix_from_filename(filename: str) -> str | None:
    """Extract audio suffix from filename."""
    return stt_service.suffix_from_filename(filename)


tts_router = TTSRouter(
    device=settings.tts_effective_device,
    external_providers=settings.tts_external_providers,
)
model_manager = ModelManager(stt_router=backend_router, tts_router=tts_router)

# A member speaks with TTS_MODEL or a model already downloaded or loaded; loading another is an
# admin's. Models found usable are remembered for a while, so a long Live or Reader session asks once.
MEMBER_MODEL_OK_S = 30.0
_member_models_ok: dict[str, float] = {}


def _member_tts_guard(model_id: str) -> None:
    if not accounts.serving_a_member() or not model_id or model_id == settings.tts_model:
        return
    now = time.monotonic()
    if _member_models_ok.get(model_id, 0.0) > now:
        return
    try:
        state = getattr(model_manager.status(model_id).state, "value", None)
    except Exception:  # noqa: BLE001 - a model whose state can't be read isn't one a member may load
        state = None
    if state not in ("loaded", "downloaded"):
        raise accounts.ModelNotAvailableError(model_id)
    _member_models_ok[model_id] = now + MEMBER_MODEL_OK_S


tts_router.model_guard = _member_tts_guard
tts_cache = get_shared_tts_cache(settings.tts_cache_dir, settings.tts_cache_max_mb, settings.tts_cache_enabled)
pronunciation_dict = PronunciationDictionary(settings.tts_pronunciation_dict or None)
voice_library = VoiceLibraryManager(
    settings.voice_library_path,
    max_count=settings.voice_library_max_count,
    max_seconds=settings.voice_library_max_seconds,
)
profile_manager = ProfileManager()
history_manager = HistoryManager()
batch_store = BatchJobStore()
batch_worker: BatchWorker | None = None
progress_service = model_service.progress_service
_download_progress = progress_service.download_progress
_download_progress_lock = progress_service.download_progress_lock
_model_operation_locks = progress_service.model_operation_locks
DEFAULT_VOICE_PRESETS = tts_service.DEFAULT_VOICE_PRESETS


def _load_voice_presets() -> list[dict]:
    """Load voice presets from config file or defaults."""
    return tts_service.load_voice_presets()


def _synthesize_array(*, text: str, model: str, voice: str, speed: float, sample_rate: int = PCM_SAMPLE_RATE, language: str | None = None, voice_library_ref: str | None = None, instructions: str | None = None):
    return tts_service.synthesize_array(
        text=text,
        model=model,
        voice=voice,
        speed=speed,
        sample_rate=sample_rate,
        language=language,
        voice_library_ref=voice_library_ref,
        instructions=instructions,
        tts_router=tts_router,
        settings=settings,
        voice_library=voice_library,
    )


# TTS_PRONUNCIATION_DICT is server-wide; the lambdas read pronunciation_dict when they speak.
conversation_manager = ConversationManager(
    profile_manager=profile_manager,
    synthesize_fn=_synthesize_array,
    pronounce_fn=lambda text: pronunciation_dict.apply(text),
)


def _text_revision_key(model: str) -> str:
    """For a backend that rewrites text before it speaks it (Supertonic): its reading's revision, so Reader parts
    follow a change in it; "" for the others, whose parts keep their ids."""
    try:
        revision = getattr(tts_router.get_backend(model), "text_revision", None)
    except Exception:  # noqa: BLE001 - a model that doesn't route has no parts to keep apart
        return ""
    return f"\ntext revision {revision}" if revision else ""


reader_store = ReaderStore()
reader_signer = MediaSigner(Path(settings.reader_cache_dir) / "media-signing.key")
reader_renderer = ReaderRenderer(
    store=reader_store,
    synthesize_fn=_synthesize_array,
    max_input_chars_fn=lambda model: tts_router.max_input_chars_for(model),
    voice_key_fn=lambda model, voice: named_voice_key(model, voice, voice_library),
    encode_fn=lambda audio, sample_rate: encode_with_ffmpeg(audio, "mp3", sample_rate),
    pronounce_fn=lambda text: pronunciation_dict.apply(text),
    speech_key_fn=lambda: pronunciation_dict.fingerprint() + post_processing_key(settings.tts_trim_silence, settings.tts_normalize_output),   # parts follow a changed dictionary or post-processing
    model_key_fn=lambda model: _text_revision_key(model),
    busy_fn=live_session_active,
    signer=reader_signer,
    cache_dir=settings.reader_cache_dir,
    lookahead_parts=settings.reader_lookahead_parts,
    part_max_chars=settings.reader_part_max_chars,
    cache_max_bytes=settings.reader_cache_max_mb * 1024 * 1024,
    media_url_ttl_s=settings.reader_media_url_ttl_s,
)
composer_manager = MultiTrackComposer(voice_library=voice_library, conversation_manager=conversation_manager)


def _tts_backend_name(model_id: str) -> str:
    return tts_service.tts_backend_name(tts_router=tts_router, model_id=model_id)


def _tts_capabilities(model_id: str) -> dict:
    return tts_service.tts_capabilities(tts_router=tts_router, model_id=model_id)


def _validate_tts_feature_support(*, model_id: str, voice_design: str | None = None, reference_audio: bytes | str | None = None) -> str | None:
    return tts_service.validate_tts_feature_support(
        tts_router=tts_router,
        model_id=model_id,
        voice_design=voice_design,
        reference_audio=reference_audio,
    )


TTS_CACHE_CLEANUP_INTERVAL_S = 30.0


async def _tts_cache_cleanup_loop() -> None:
    while True:
        await asyncio.sleep(TTS_CACHE_CLEANUP_INTERVAL_S)
        try:
            await asyncio.get_running_loop().run_in_executor(None, tts_cache.evict_if_needed)
        except Exception:
            # One failed pass (a file removed under it, a full disk) must not end eviction for good.
            logger.warning("TTS cache cleanup failed; retrying in %gs", TTS_CACHE_CLEANUP_INTERVAL_S, exc_info=True)


# An isolated worker starts on its own, often after this server: retry while it is offline.
TTS_WARM_RETRY_S = 15.0
TTS_WARM_ATTEMPTS = 20


async def _warm_default_tts() -> None:
    """Load TTS_MODEL off the event loop, so the first speech request finds it loaded."""
    for attempt in range(TTS_WARM_ATTEMPTS):
        if attempt:
            await asyncio.sleep(TTS_WARM_RETRY_S)
        try:
            loaded = await asyncio.to_thread(model_manager.warm_default_tts)
        except Exception:
            logger.warning("Failed to preload default TTS model %s", settings.tts_model, exc_info=True)
            return
        if loaded is not None:
            return
    logger.info("Not preloading TTS_MODEL %s: its provider stayed offline", settings.tts_model)


def _stt_preload_ids() -> list[str]:
    return [model_id.strip() for model_id in (settings.stt_preload_models or "").split(",") if model_id.strip()]


async def _preload_stt_models(model_ids: list[str]) -> None:
    """Load STT_PRELOAD_MODELS one after another, off the event loop, after the server has started.

    A first load can take minutes (Parakeet on a GPU downloads and converts its files: about 7), and the server
    answers meanwhile: a request for a model being preloaded joins its fetch and load instead of starting another.
    """
    for model_id in model_ids:
        logger.info("Preloading STT model %s in the background", model_id)
        started = time.monotonic()
        try:
            # The download is awaited without a thread, so a shutdown meanwhile waits for none.
            future = await asyncio.to_thread(model_manager.start_preload_fetch, model_id, "stt")
            if future is not None:
                await await_fetch(future)
            await asyncio.to_thread(model_manager.preload, model_id, "stt")
        except Exception as exc:
            logger.warning("Failed to preload STT model %s: %s", model_id, exc)
            continue
        logger.info("Preloaded STT model %s in %.1f s", model_id, time.monotonic() - started)


def claim_legacy_data(current) -> None:
    """At the first start with accounts, what was saved before them becomes the first admin's: studio.db's rows
    (once: migration 10), the voice library's recordings and the batch jobs; the AI assistants the first admin saved
    for itself in a build that kept them per account become the server's. Unchanged imported presets become the
    shared ones instead. Nothing is deleted; a line says what moved."""
    admin = accounts.store_for(current).first_admin()
    if admin is None:
        return
    owner = admin["id"]
    presets = tts_service.load_voice_presets()
    shared = profile_manager.share_unchanged_imports(presets)
    share_legacy_recordings(presets)
    claimed = claim_legacy_rows(owner)
    moved = {
        "recordings": voice_library.claim_legacy(owner),
        "batch jobs": batch_store.claim_legacy(owner),
    }
    parts = [f"{count} {table}" for table, count in {**claimed, **moved}.items() if count]
    if shared:
        parts.append(f"{shared} presets shared with every account")
    if parts:
        logger.info("Saved before accounts, now %r's: %s", admin["username"], ", ".join(parts))
    adopted, _kept = assistant.connection.adopt_account_files(owner, current)
    if adopted:
        logger.info("The AI assistants %r saved are now the server's, for every account to pick from", admin["username"])


@ownership.on_account_removed
def _remove_account(user_id: int) -> int:
    """Delete everything a deleted account saved, in every store, and stop its work. Returns how many items there
    were."""
    removed = history_manager.remove_owner(user_id)
    removed += conversation_manager.remove_owner(user_id)
    removed += composer_manager.remove_owner(user_id)
    removed += profile_manager.remove_owner(user_id)
    document_ids, part_paths = reader_store.remove_owner(user_id)
    removed += len(document_ids)
    from src.reader import assistant_jobs

    runner = assistant_jobs.get_runner()
    for document_id in document_ids:
        reader_renderer.forget_document(document_id)
        if runner is not None:
            runner.forget_document(document_id)
        shutil.rmtree(reader_renderer.cache_dir / document_id, ignore_errors=True)
    for path in part_paths:
        Path(path).unlink(missing_ok=True)
    removed += voice_library.remove_owner(user_id)
    batch_jobs = batch_store.remove_owner(user_id)
    for job_id in batch_jobs:
        shutil.rmtree(batch_store.audio_dir(job_id), ignore_errors=True)
    removed += len(batch_jobs)
    removed += assistant.connection.remove_owner(user_id, settings)
    assistant.forget_account_soon(user_id)
    if removed:
        logger.info("Deleted %d items of deleted account %d", removed, user_id)
    return removed


def sweep_deleted_accounts(current) -> int:
    """At startup: delete what deleted accounts left behind (a request that saved after the delete, or a stop in the
    middle of one), with the removers deleting an account uses, which touch only that account's items. Their ids are
    refused from now on (ownership.owner_id). Returns how many items were left."""
    retired = accounts.store_for(current).retired_ids()
    ownership.retire(retired)
    left = sum(ownership.remove_account_data(user_id) for user_id in retired)
    if left:
        logger.info("Removed %d items left by %d deleted accounts", left, len(retired))
    return left


def share_legacy_recordings(presets: list[dict]) -> list[str]:
    """Migration 11, once, at the first start with accounts: the recordings saved before accounts (the library's own
    folder, the server's then) that the shared presets and named voices, or TTS_VOICES_CONFIG, name are copied to the
    shared folder, which every account reads. A recording an account saves is never shared. Each one copied is logged
    by name. Returns their names."""
    names = profile_manager.shared_recordings() | {
        preset.get("reference_audio_id") for preset in presets if isinstance(preset, dict)}
    with once(11) as first:
        copied = voice_library.share_legacy(names) if first else []
    for name in copied:
        logger.info("Voice library: %r, a recording from before accounts that a shared preset names, is now shared "
                    "with every account (an admin can delete it: DELETE /api/voices/library-shared/{name})", name)
    return copied


def check_accounts(current) -> None:
    """Open the accounts store (creating the first admin when it has none) and say how many accounts there are."""
    store = accounts.store_for(current)
    logger.info("Accounts: %d in %s", store.user_count(), store.path)
    if any(user["default_password"] and not user["disabled"] for user in store.list_users()):
        logger.warning("The admin account still has its default password: sign in from this machine or the local "
                       "network and change it.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Open Speech v%s starting up", get_runtime_version())
    logger.info("Default STT model: %s", settings.stt_model)
    logger.info("Default TTS model: %s", settings.tts_model)
    logger.info("Device: %s, Compute: %s", settings.stt_device, settings.stt_compute_type)

    init_db()
    check_accounts(settings)
    claim_legacy_data(settings)
    sweep_deleted_accounts(settings)
    profile_manager.import_presets(tts_service.load_voice_presets())

    global batch_worker
    batch_worker = BatchWorker(batch_store, backend_router, max_concurrent=settings.os_batch_workers)

    recover_interrupted_jobs(batch_store)

    try:
        Path(settings.os_composer_dir).mkdir(parents=True, exist_ok=True)
    except PermissionError:
        Path("data/composer").mkdir(parents=True, exist_ok=True)

    # The card's size sets the GPU memory guard's cap on big models (OS_GPU_MAX_BIG_MODELS=auto); NVML answers at once.
    logger.info(await asyncio.to_thread(model_manager.gpu_guard.describe))

    lifecycle = ModelLifecycleManager(model_manager)
    lifecycle.start()
    logger.info(
        "Model lifecycle manager started (TTL=%ds, max_loaded=%d)",
        settings.os_model_ttl,
        settings.os_max_loaded_models,
    )

    cleanup_task = None
    if settings.tts_cache_enabled:
        cleanup_task = asyncio.create_task(_tts_cache_cleanup_loop(), name="tts-cache-cleanup")

    wyoming_task = None
    if settings.os_wyoming_enabled:
        from src.wyoming.server import start_wyoming_server

        wyoming_task = await start_wyoming_server(
            host=settings.os_wyoming_host,
            port=settings.os_wyoming_port,
            stt_router=backend_router,
            tts_router=tts_router,
        )
        logger.info("Wyoming protocol server enabled on %s:%d", settings.os_wyoming_host, settings.os_wyoming_port)

    # Startup does not wait for it: the server and Wyoming answer while the models load.
    stt_preload_task = None
    if _stt_preload_ids():
        stt_preload_task = asyncio.create_task(_preload_stt_models(_stt_preload_ids()), name="stt-preload")

    if settings.tts_enabled and settings.tts_preload_models:
        for model_id in settings.tts_preload_models.split(","):
            model_id = model_id.strip()
            if model_id:
                try:
                    logger.info("Preloading TTS model: %s", model_id)
                    model_manager.preload(model_id, "tts")
                except Exception as exc:
                    logger.warning("Failed to preload TTS model %s: %s", model_id, exc)

    # Startup does not wait for it; a speech request meanwhile loads the model itself.
    warm_task = None
    if settings.tts_enabled and settings.tts_preload_default:
        warm_task = asyncio.create_task(_warm_default_tts(), name="tts-default-preload")

    # The AI clients start: the server's own (the default assistant's) now, and each account's on its first use.
    # Their users stop through assistant.on_close.
    assistant.set_client(assistant.AssistantClient.from_settings(settings) if settings.assistant_enabled else None,
                         assistant_id=assistant.connection.active_id(settings) or "")
    if settings.assistant_enabled:
        logger.info("AI assistant on: %s", assistant.get_client().host)

    yield

    await assistant.close_client()
    for task in (stt_preload_task, warm_task):
        if task is not None:
            # A load running in its thread finishes there; the task stops waiting for it.
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
    if wyoming_task is not None:
        wyoming_task.cancel()
        try:
            await wyoming_task
        except asyncio.CancelledError:
            pass
    if cleanup_task is not None:
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass

    if batch_worker and batch_worker._tasks:
        logger.info("Cancelling %d in-flight batch jobs on shutdown", len(batch_worker._tasks))
        for task in list(batch_worker._tasks.values()):
            task.cancel()
        if batch_worker._tasks:
            await asyncio.gather(*list(batch_worker._tasks.values()), return_exceptions=True)

    # Diarization pipelines stay cached, with their GPU memory, until released here.
    try:
        await asyncio.to_thread(unload_pipelines)
    except Exception:
        logger.warning("Failed to release diarization pipelines on shutdown", exc_info=True)

    await asyncio.get_running_loop().run_in_executor(None, reader_renderer.stop)
    await lifecycle.stop()


# A 422 names at most this many errors, each with its input cut short. Pydantic makes one error per invalid list
# item, and FastAPI's str(exc) formats every one, with += in a loop, on the event loop: a 200 KB body of zeros froze
# the server for seconds and answered 16 MB.
VALIDATION_ERRORS_SHOWN = 10


class _ClippedRepr(reprlib.Repr):
    """A repr cut to a few items and characters: an error's input can be the whole body or list."""

    def __init__(self) -> None:
        super().__init__()
        self.maxlevel = 3
        self.maxstring = self.maxother = 300
        self.maxlist = self.maxdict = 10
        self.maxtuple = 20  # a 'loc'

    def repr_dict(self, x, level):
        # reprlib sorts every key before it takes the first few.
        if not x:
            return "{}"
        if level <= 0:
            return "{...}"
        pieces = [f"{self.repr1(k, level - 1)}: {self.repr1(v, level - 1)}" for k, v in islice(x.items(), self.maxdict)]
        if len(x) > self.maxdict:
            pieces.append("...")
        return "{" + ", ".join(pieces) + "}"


_clipped_repr = _ClippedRepr().repr


def _validation_message(errors) -> str:
    """FastAPI's message, bounded: "N validation errors:", then one repr per error, which the web UI reads."""
    count = len(errors)
    lines = [f"{count} validation error{'' if count == 1 else 's'}:"]
    lines += [f"  {_clipped_repr(error)}" for error in islice(errors, VALIDATION_ERRORS_SHOWN)]
    if count > VALIDATION_ERRORS_SHOWN:
        lines.append(f"  ... and {count - VALIDATION_ERRORS_SHOWN} more")
    return "\n".join(lines)


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(_request: Request, exc: StarletteHTTPException):
        detail = exc.detail
        if isinstance(detail, dict):
            message = str(detail.get("message") or detail.get("detail") or detail)
            code = str(detail.get("code") or "http_error")
        else:
            message = str(detail)
            code = "http_error"
        return JSONResponse(
            status_code=exc.status_code,
            # A message that echoes the request (a model or voice name) may hold half an emoji, which UTF-8 can't encode.
            content={"error": {"message": repair_surrogates(message), "code": repair_surrogates(code)}},
            # Allow on a 405 (RFC 9110), Retry-After and the like.
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(ownership.SharedReadOnlyError)
    async def shared_read_only_handler(_request: Request, exc: ownership.SharedReadOnlyError):
        return JSONResponse(status_code=403, content={"error": {"message": str(exc), "code": exc.code}})

    @app.exception_handler(accounts.ModelNotAvailableError)
    async def model_not_available_handler(_request: Request, exc: accounts.ModelNotAvailableError):
        return JSONResponse(status_code=403, content={"error": {"message": str(exc), "code": exc.code}})

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request: Request, exc: RequestValidationError):
        # Not str(exc): see _validation_message. It also names the route's source file.
        return JSONResponse(
            status_code=422,
            content={"error": {"message": repair_surrogates(_validation_message(exc.errors())), "code": "validation_error"}},
        )

    # Starlette runs this one in ServerErrorMiddleware, outside SecurityMiddleware, so it adds the security
    # headers and, for a listed origin or `*`, the CORS headers itself: without them a browser page gets a
    # network error instead of this JSON. Starlette then re-raises, and uvicorn logs the traceback ("Exception
    # in ASGI application"); this line names the request. The exception text can hold paths: it is never sent.
    @app.exception_handler(Exception)
    async def unexpected_exception_handler(request: Request, exc: Exception):
        logger.error("Unhandled %s in %s %s", type(exc).__name__, request.method, request.scope.get("path", ""))
        return JSONResponse(
            status_code=500,
            content={"error": {"message": "Internal server error", "code": "internal_error"}},
            headers={**hardening_headers(), **cors_headers(request.headers)},
        )


def _configure_middleware(app: FastAPI) -> None:
    # Host checks, CORS (OS_CORS_ORIGINS), auth, rate limits, body size and security headers.
    app.add_middleware(SecurityMiddleware)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    # Swagger UI and ReDoc load unpinned scripts from a CDN, on the origin where the web UI keeps its API
    # key, so they are served only with OS_API_DOCS=true. The schema at /openapi.json is always there.
    docs = settings.os_api_docs
    app = FastAPI(
        title="Open Speech",
        description="OpenAI-compatible speech server",
        version=get_runtime_version(),
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url="/redoc" if docs else None,
    )

    _register_exception_handlers(app)
    _configure_middleware(app)

    app.include_router(create_auth_router())
    app.include_router(
        stt_routes.create_router(
            get_settings=lambda: settings,
            get_backend_router=lambda: backend_router,
            get_history_manager=lambda: history_manager,
            get_diarizer_cls=lambda: PyannoteDiarizer,
            get_attach_speakers_fn=lambda: attach_text_to_speakers,
        )
    )
    app.include_router(streaming_routes.create_router())
    app.include_router(
        realtime_routes.create_router(
            get_settings=lambda: settings,
            get_tts_router=lambda: tts_router,
            get_pronunciation_dict=lambda: pronunciation_dict,
            get_voice_library=lambda: voice_library,
            get_model_manager=lambda: model_manager,
        )
    )
    app.include_router(
        batch_routes.create_router(
            get_settings=lambda: settings,
            get_batch_worker=lambda: batch_worker,
            get_batch_store=lambda: batch_store,
        )
    )
    app.include_router(
        model_routes.create_router(
            get_settings=lambda: settings,
            get_backend_router=lambda: backend_router,
            get_tts_router=lambda: tts_router,
            get_model_manager=lambda: model_manager,
            get_progress_service=lambda: progress_service,
        )
    )
    app.include_router(
        tts_routes.create_router(
            get_settings=lambda: settings,
            get_tts_router=lambda: tts_router,
            get_tts_cache=lambda: tts_cache,
            get_pronunciation_dict=lambda: pronunciation_dict,
            get_history_manager=lambda: history_manager,
            get_voice_library=lambda: voice_library,
            get_model_manager=lambda: model_manager,
        )
    )
    app.include_router(
        studio_routes.create_router(
            get_settings=lambda: settings,
            get_voice_library=lambda: voice_library,
            get_profile_manager=lambda: profile_manager,
            get_history_manager=lambda: history_manager,
            get_conversation_manager=lambda: conversation_manager,
            get_composer_manager=lambda: composer_manager,
            get_tts_router=lambda: tts_router,
            get_model_manager=lambda: model_manager,
        )
    )
    if settings.reader_enabled:
        app.include_router(
            reader_routes.create_router(
                get_settings=lambda: settings,
                get_store=lambda: reader_store,
                get_renderer=lambda: reader_renderer,
                get_signer=lambda: reader_signer,
                check_tts_model=lambda model: _member_tts_guard(model),
            )
        )
    app.include_router(
        assistant_routes.create_router(
            get_settings=lambda: settings,
            get_tts_router=lambda: tts_router,
            get_voice_library=lambda: voice_library,
            get_pronunciation_dict=lambda: pronunciation_dict,
        )
    )
    app.include_router(
        health_routes.create_router(
            get_runtime_version=get_runtime_version,
            get_backend_router=lambda: backend_router,
            get_assets=lambda: web_routes.asset_version(STATIC_DIR),
        )
    )

    app.include_router(server_routes.create_router(get_settings=lambda: settings))
    app.include_router(web_routes.create_router(static_dir=STATIC_DIR))
    app.mount("/static", web_routes.RevalidatingStaticFiles(directory=str(STATIC_DIR)), name="static")
    return app


app = create_app()


def main() -> None:
    """Serve the app with uvicorn: `python -m src.main`, as the image's entrypoint runs it."""
    import uvicorn

    from src import tls

    kwargs: dict = dict(host=settings.os_host, port=settings.os_port,
                        log_level=uvicorn_log_level(settings.os_log_level))

    if not settings.os_ssl_enabled:
        logger.info("Listening on http://%s:%d", settings.os_host, settings.os_port)
        uvicorn.run(app, **kwargs)
        return

    kwargs["ssl_certfile"], kwargs["ssl_keyfile"] = tls.prepare(settings)
    logger.info("Listening on https://%s:%d", settings.os_host, settings.os_port)
    # As uvicorn.run, keeping the TLS context: a certificate uploaded in Settings is served while it runs.
    config = uvicorn.Config(app, **kwargs)
    config.load()
    tls.serving(config.ssl, lambda cert, key: uvicorn.config.create_ssl_context(
        certfile=cert, keyfile=key, password=None, ssl_version=config.ssl_version, cert_reqs=config.ssl_cert_reqs,
        ca_certs=config.ssl_ca_certs, ciphers=config.ssl_ciphers))
    server = uvicorn.Server(config)
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    if not server.started:
        sys.exit(3)


if __name__ == "__main__":
    main()
